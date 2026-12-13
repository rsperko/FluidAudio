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
        try output(wholeValues)
    }

    private static func empty() throws -> MLMultiArray {
        try output([Float](repeating: 0, count: 64))
    }

    private static let wholeValues = (0..<64).map { Float($0 % 7) - 2.5 }

    /// A stride-padded Float16 output, which the locked read cannot copy.
    private static func strided() throws -> MLMultiArray {
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: 128 * 2, alignment: 64)
        buffer.initializeMemory(as: UInt8.self, repeating: 0, count: 128 * 2)
        return try MLMultiArray(
            dataPointer: buffer, shape: [1, 4, 16], dataType: .float16, strides: [128, 32, 1],
            deallocator: { $0.deallocate() })
    }

    /// Hands back the same output arrays on every read, writing whole values
    /// into the outputs named in `lateWrites` only on their second read: an
    /// output that was not in place when first read.
    private final class Outputs: NSObject, MLFeatureProvider {
        private let arrays: [String: MLMultiArray]
        private let lateWrites: Set<String>
        private var reads: [String: Int] = [:]

        init(_ arrays: [String: MLMultiArray], lateWrites: Set<String> = []) {
            self.arrays = arrays
            self.lateWrites = lateWrites
        }

        var featureNames: Set<String> { Set(arrays.keys) }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            guard let array = arrays[featureName] else { return nil }
            reads[featureName, default: 0] += 1
            if reads[featureName] == 2, lateWrites.contains(featureName) {
                for (index, value) in KokoroAneStepCheckTests.wholeValues.enumerated() {
                    array[index] = NSNumber(value: value)
                }
            }
            return MLFeatureValue(multiArray: array)
        }
    }

    private struct Run {
        var providers: [Outputs]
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

    func testTheLockedReadCopiesCompactFloat16AndFloat32OutputsOnly() throws {
        let source = try Self.whole()
        let copy = try XCTUnwrap(KokoroAneArrays.float16ArrayReadingLocked(source))
        XCTAssertEqual(KokoroAneArrays.readFloats(copy), Self.wholeValues)
        let values = (0..<8).map { Float($0) - 3.5 }
        let float32 = try KokoroAneArrays.float32Array(shape: [1, 2, 4], from: values)
        let converted = try XCTUnwrap(KokoroAneArrays.float16ArrayReadingLocked(float32))
        XCTAssertEqual(converted.dataType, .float16)
        XCTAssertEqual(KokoroAneArrays.readFloats(converted), values)
        XCTAssertNil(try KokoroAneArrays.float16ArrayReadingLocked(try Self.strided()))
    }

    func testWholeOutputsNeedNothing() async throws {
        var run = Run(providers: [Outputs(["en": try Self.whole(), "asr": try Self.whole()])])
        let checked = try await KokoroAneSynthesizer.checkedStage(.alignment) { run.next() }
        XCTAssertEqual(run.count, 1)
        XCTAssertEqual(checked.check, .notNeeded(zeroShare: 0))
        XCTAssertNil(checked.check.shape)
    }

    func testAnOutputInPlaceByTheSecondReadIsFixedByReread() async throws {
        var run = Run(providers: [Outputs(["en": try Self.whole(), "asr": try Self.empty()], lateWrites: ["asr"])])
        let checked = try await KokoroAneSynthesizer.checkedStage(.alignment) { run.next() }
        XCTAssertEqual(run.count, 1)
        XCTAssertEqual(
            checked.check, KokoroAneStepCheck(outcome: .fixedByReread, step: .alignment, outputs: [.asr], zeroShare: 1))
        XCTAssertEqual(checked.check.shape, .b)
        XCTAssertEqual(checked.arrays.map(KokoroAneArrays.readFloats), [Self.wholeValues, Self.wholeValues])
    }

    func testAStageWholeOnTheSecondRunIsFixedByRerun() async throws {
        var run = Run(providers: [
            Outputs(["en": try Self.empty(), "asr": try Self.empty()]),
            Outputs(["en": try Self.whole(), "asr": try Self.whole()]),
        ])
        let checked = try await KokoroAneSynthesizer.checkedStage(.alignment) { run.next() }
        XCTAssertEqual(run.count, 2)
        XCTAssertEqual(
            checked.check,
            KokoroAneStepCheck(outcome: .fixedByRerun, step: .alignment, outputs: [.en, .asr], zeroShare: 1))
        XCTAssertEqual(checked.check.shape, .a)
        XCTAssertEqual(checked.arrays.map(KokoroAneArrays.readFloats), [Self.wholeValues, Self.wholeValues])
    }

    func testAnOutputTheLockedReadCannotCopyIsRunAgainRatherThanReadAgain() async throws {
        var run = Run(providers: [
            Outputs(["d": try Self.whole(), "t_en": try Self.strided()], lateWrites: ["t_en"]),
            Outputs(["d": try Self.whole(), "t_en": try Self.whole()]),
        ])
        let checked = try await KokoroAneSynthesizer.checkedStage(.postAlbert) { run.next() }
        XCTAssertEqual(run.count, 2)
        XCTAssertEqual(checked.check.outcome, .fixedByRerun)
    }

    func testAStageStillEmptyAfterARerunFallsBack() async throws {
        var run = Run(providers: [Outputs(["d": try Self.whole(), "t_en": try Self.empty()])])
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
            KokoroAneSynthesisResult(
                samples: [0.1], sampleRate: 24_000, encoderTokens: 1, acousticFrames: 1, timings: .init(),
                stepCheck: check)
        }
        let rerun = KokoroAneStepCheck(outcome: .fixedByRerun, step: .alignment, outputs: [.en, .asr], zeroShare: 1)
        XCTAssertEqual(
            KokoroAneSynthesisResult.concatenating([part(.notNeeded(zeroShare: 0.001)), part(rerun)]).stepCheck, rerun)
        XCTAssertNil(KokoroAneSynthesisResult.concatenating([part(nil), part(nil)]).stepCheck)
    }
}
