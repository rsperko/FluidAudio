@preconcurrency import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// PostAlbert and Alignment outputs that come back empty are read again, run
/// again, or refused, and the result says which.
final class KokoroAneStepCheckTests: XCTestCase {

    private static func output(_ values: [Float]) throws -> MLMultiArray {
        try KokoroAneArrays.float16Array(shape: [1, 4, values.count / 4], from: values)
    }

    private static func whole() throws -> MLMultiArray {
        try output((0..<64).map { Float($0 % 7) - 2.5 })
    }

    private static func empty() throws -> MLMultiArray {
        try output([Float](repeating: 0, count: 64))
    }

    /// Serves each output's reads in turn, so a test can empty the first read
    /// and not the next.
    private final class Reads: NSObject, MLFeatureProvider {
        private var reads: [String: [MLMultiArray]]

        init(_ reads: [String: [MLMultiArray]]) { self.reads = reads }

        var featureNames: Set<String> { Set(reads.keys) }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            guard let queue = reads[featureName], let next = queue.first else { return nil }
            if queue.count > 1 { reads[featureName] = Array(queue.dropFirst()) }
            return MLFeatureValue(multiArray: next)
        }
    }

    private struct Run {
        var providers: [Reads]
        var count = 0

        mutating func next() -> MLFeatureProvider {
            defer { count += 1 }
            return providers[min(count, providers.count - 1)]
        }
    }

    func testAnOutputIsEmptyOnlyWhenMoreThanHalfZeros() throws {
        XCTAssertEqual(KokoroAneArrays.zeroShare(try Self.empty()), 1)
        XCTAssertEqual(KokoroAneArrays.zeroShare(try Self.whole()), 0)
        var sparse = (0..<1000).map { Float($0 + 1) }
        for index in 0..<3 { sparse[index] = 0 }
        XCTAssertEqual(KokoroAneArrays.zeroShare(try Self.output(sparse)), 0.003, accuracy: 1e-9)
        let negativeZeros = [Float](repeating: -0.0, count: 33) + [Float](repeating: 1, count: 31)
        XCTAssertGreaterThan(KokoroAneArrays.zeroShare(try Self.output(negativeZeros)), KokoroAneArrays.emptyZeroShare)
        let half = [Float](repeating: 0, count: 32) + [Float](repeating: 1, count: 32)
        XCTAssertFalse(KokoroAneArrays.zeroShare(try Self.output(half)) > KokoroAneArrays.emptyZeroShare)
    }

    func testTheLockedReadCopiesFloat16AndFloat32Outputs() throws {
        let source = try Self.whole()
        XCTAssertEqual(
            KokoroAneArrays.readFloats(try KokoroAneArrays.float16ArrayReadingLocked(source)),
            KokoroAneArrays.readFloats(source))
        let values = (0..<8).map { Float($0) - 3.5 }
        let float32 = try KokoroAneArrays.float32Array(shape: [1, 2, 4], from: values)
        let copy = try KokoroAneArrays.float16ArrayReadingLocked(float32)
        XCTAssertEqual(copy.dataType, .float16)
        XCTAssertEqual(KokoroAneArrays.readFloats(copy), values)
    }

    func testWholeOutputsNeedNothing() async throws {
        var run = Run(providers: [Reads(["en": [try Self.whole()], "asr": [try Self.whole()]])])
        let checked = try await KokoroAneSynthesizer.checkedStage(.alignment) { run.next() }
        XCTAssertEqual(run.count, 1)
        XCTAssertEqual(checked.check, .notNeeded(zeroShare: 0))
        XCTAssertNil(checked.check.shape)
    }

    func testAnOutputWholeOnTheSecondReadIsFixedByReread() async throws {
        var run = Run(providers: [
            Reads(["en": [try Self.whole()], "asr": [try Self.empty(), try Self.whole()]])
        ])
        let checked = try await KokoroAneSynthesizer.checkedStage(.alignment) { run.next() }
        XCTAssertEqual(run.count, 1)
        XCTAssertEqual(
            checked.check, KokoroAneStepCheck(outcome: .fixedByReread, step: .alignment, outputs: [.asr], zeroShare: 1))
        XCTAssertEqual(checked.check.shape, .b)
        XCTAssertEqual(KokoroAneArrays.readFloats(checked.arrays[1]), KokoroAneArrays.readFloats(try Self.whole()))
    }

    func testAStageWholeOnTheSecondRunIsFixedByRerun() async throws {
        var run = Run(providers: [
            Reads(["en": [try Self.empty()], "asr": [try Self.empty()]]),
            Reads(["en": [try Self.whole()], "asr": [try Self.whole()]]),
        ])
        let checked = try await KokoroAneSynthesizer.checkedStage(.alignment) { run.next() }
        XCTAssertEqual(run.count, 2)
        XCTAssertEqual(
            checked.check,
            KokoroAneStepCheck(outcome: .fixedByRerun, step: .alignment, outputs: [.en, .asr], zeroShare: 1))
        XCTAssertEqual(checked.check.shape, .a)
        XCTAssertFalse(checked.arrays.contains { KokoroAneArrays.zeroShare($0) > 0 })
    }

    func testAStageStillEmptyAfterARerunFallsBack() async throws {
        var run = Run(providers: [Reads(["d": [try Self.whole()], "t_en": [try Self.empty()]])])
        do {
            _ = try await KokoroAneSynthesizer.checkedStage(.postAlbert) { run.next() }
            XCTFail("Expected emptyStageOutput")
        } catch KokoroAneError.emptyStageOutput(let check) {
            XCTAssertEqual(
                check, KokoroAneStepCheck(outcome: .fellBack, step: .postAlbert, outputs: [.tEn], zeroShare: 1))
            XCTAssertEqual(check.shape, .b)
        }
        XCTAssertEqual(run.count, 2)
    }

    func testTheErrorNamesTheStageAndOutputsOnly() {
        let error = KokoroAneError.emptyStageOutput(
            KokoroAneStepCheck(outcome: .fellBack, step: .alignment, outputs: [.asr, .en], zeroShare: 1))
        XCTAssertEqual(
            error.errorDescription,
            "KokoroAne stage 'alignment' returned mostly zeros in en, asr after reading again and running again.")
    }

    func testShapes() {
        func shape(
            _ step: KokoroAneStepCheck.Step, _ outputs: Set<KokoroAneStepCheck.Output>
        ) -> KokoroAneStepCheck.Shape? {
            KokoroAneStepCheck(outcome: .fixedByRerun, step: step, outputs: outputs, zeroShare: 1).shape
        }
        XCTAssertEqual(shape(.alignment, [.en, .asr]), .a)
        XCTAssertEqual(shape(.postAlbert, [.d, .tEn]), .a)
        XCTAssertEqual(shape(.alignment, [.asr]), .b)
        XCTAssertEqual(shape(.postAlbert, [.tEn]), .b)
        XCTAssertEqual(shape(.alignment, [.en]), .firstOutputOnly)
        XCTAssertEqual(shape(.postAlbert, [.d]), .firstOutputOnly)
    }

    func testCombiningKeepsTheFirstMostSevereOrTheHighestZeroShare() {
        let reread = KokoroAneStepCheck(outcome: .fixedByReread, step: .postAlbert, outputs: [.d], zeroShare: 0.9)
        let rerun = KokoroAneStepCheck(outcome: .fixedByRerun, step: .alignment, outputs: [.asr], zeroShare: 1)
        let laterRerun = KokoroAneStepCheck(outcome: .fixedByRerun, step: .postAlbert, outputs: [.tEn], zeroShare: 0.8)
        XCTAssertNil(KokoroAneStepCheck.combined([]))
        XCTAssertEqual(
            KokoroAneStepCheck.combined([.notNeeded(zeroShare: 0.002), reread, rerun, laterRerun]), rerun)
        XCTAssertEqual(
            KokoroAneStepCheck.combined([.notNeeded(zeroShare: 0.002), .notNeeded(zeroShare: 0.003)]),
            .notNeeded(zeroShare: 0.003))
    }

    func testChunkedResultsCombineTheirChecks() {
        func part(_ check: KokoroAneStepCheck?) -> KokoroAneSynthesisResult {
            var result = KokoroAneSynthesisResult(
                samples: [0.1], sampleRate: 24_000, encoderTokens: 1, acousticFrames: 1, timings: .init())
            result.stepCheck = check
            return result
        }
        let rerun = KokoroAneStepCheck(outcome: .fixedByRerun, step: .alignment, outputs: [.en, .asr], zeroShare: 1)
        XCTAssertEqual(
            KokoroAneSynthesisResult.concatenating([part(.notNeeded(zeroShare: 0.001)), part(rerun)]).stepCheck, rerun)
        XCTAssertNil(KokoroAneSynthesisResult.concatenating([part(nil), part(nil)]).stepCheck)
    }
}
