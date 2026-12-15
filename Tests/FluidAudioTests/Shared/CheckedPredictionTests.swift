@preconcurrency import CoreML
import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14, iOS 17, *)
final class CheckedPredictionTests: XCTestCase {

    private static let shippedEncoderInputs = [
        ExpectedModelInput(name: "input_features", shape: .exact([1, 128, 3500])),
        ExpectedModelInput(name: "feature_length", shape: .exact([1])),
    ]

    private static func paddedMel() -> [[Float]] {
        Array(repeating: Array(repeating: 0.5, count: 3500), count: CohereAsrConfig.numMelBins)
    }

    private static func provider(_ values: [String: MLFeatureValue]) throws -> MLFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: values)
    }

    private static func array(_ shape: [Int], _ type: MLMultiArrayDataType = .float32) throws -> MLFeatureValue {
        MLFeatureValue(multiArray: try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type))
    }

    private func assertMismatch(
        _ provider: MLFeatureProvider, on name: String, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertThrowsError(
            try ExpectedModelInput.validate(provider, against: Self.shippedEncoderInputs), file: file, line: line
        ) { error in
            guard case .inputMismatch(let failing, _, _) = error as? CoreMLPredictionError else {
                return XCTFail("expected an input mismatch, got \(error)", file: file, line: line)
            }
            XCTAssertEqual(failing, name, file: file, line: line)
        }
    }

    func testEncoderInputsMatchTheShippedEncoderDescriptions() throws {
        let (provider, mel) = try CoherePipeline.encoderInputs(paddedMel: Self.paddedMel(), featureLength: 1_200)
        XCTAssertNoThrow(try ExpectedModelInput.validate(provider, against: Self.shippedEncoderInputs))
        XCTAssertEqual(mel.shape, [1, 128, 3500])
        XCTAssertEqual(provider.featureValue(for: "feature_length")?.multiArrayValue?[0].intValue, 1_200)
    }

    func testEncoderInputsMatchTheInstalledEncoders() async throws {
        guard #available(macOS 15, iOS 18, *) else { throw XCTSkip("MLModelAsset descriptions need macOS 15") }
        let root = ProcessInfo.processInfo.environment["FLUIDAUDIO_COHERE_MODELS_DIR"].map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        let encoders = [CohereAsrConfig.Model.transcribe2, .transcribe2Nano].compactMap { model -> URL? in
            guard let root else { return nil }
            let url = root.appendingPathComponent(model.repo.folderName)
                .appendingPathComponent(ModelNames.CohereTranscribe.encoderV3CompiledFile)
            return FileManager.default.fileExists(atPath: url.path) ? url : nil
        }
        guard !encoders.isEmpty else { throw XCTSkip("Set FLUIDAUDIO_COHERE_MODELS_DIR to a folder with the models") }
        let (provider, _) = try CoherePipeline.encoderInputs(paddedMel: Self.paddedMel(), featureLength: 3_500)
        for url in encoders {
            let description = try await MLModelAsset(url: url).modelDescription
            let expected = description.inputDescriptionsByName.values.map(ExpectedModelInput.init)
            XCTAssertEqual(Set(expected.map(\.name)), ["input_features", "feature_length"], url.path)
            XCTAssertNoThrow(try ExpectedModelInput.validate(provider, against: expected), url.path)
        }
    }

    func testARankZeroFeatureLengthIsRefused() throws {
        assertMismatch(
            try Self.provider([
                "input_features": try Self.array([1, 128, 3500]),
                "feature_length": MLFeatureValue(int64: 1_200),
            ]), on: "feature_length")
    }

    func testAWrongRankOrShapeIsRefused() throws {
        assertMismatch(
            try Self.provider([
                "input_features": try Self.array([128, 3500]),
                "feature_length": try Self.array([1], .int32),
            ]), on: "input_features")
        assertMismatch(
            try Self.provider([
                "input_features": try Self.array([1, 128, 3000]),
                "feature_length": try Self.array([1], .int32),
            ]), on: "input_features")
    }

    func testAMissingInputIsRefused() throws {
        assertMismatch(try Self.provider(["input_features": try Self.array([1, 128, 3500])]), on: "feature_length")
    }

    func testFlexibleShapesAcceptOnlyWhatTheyDescribe() throws {
        let ranged = [ExpectedModelInput(name: "x", shape: .ranges([1...1, 1...8]))]
        XCTAssertNoThrow(try ExpectedModelInput.validate(try Self.provider(["x": try Self.array([1, 8])]), against: ranged))
        XCTAssertThrowsError(try ExpectedModelInput.validate(try Self.provider(["x": try Self.array([1, 9])]), against: ranged))
        XCTAssertThrowsError(try ExpectedModelInput.validate(try Self.provider(["x": try Self.array([1])]), against: ranged))
        let enumerated = [ExpectedModelInput(name: "x", shape: .enumerated([[1, 4], [1, 8]]))]
        XCTAssertNoThrow(
            try ExpectedModelInput.validate(try Self.provider(["x": try Self.array([1, 4])]), against: enumerated))
        XCTAssertThrowsError(
            try ExpectedModelInput.validate(try Self.provider(["x": try Self.array([1, 6])]), against: enumerated))
    }

    func testARaisedCoreMLExceptionBecomesASwiftError() throws {
        let input = try Self.provider(["input_features": try Self.array([1, 128, 3500])])
        XCTAssertThrowsError(try RaisingModel().catchingPrediction(from: input, options: MLPredictionOptions())) {
            error in
            XCTAssertEqual(
                error as? CoreMLPredictionError,
                .exception(name: NSExceptionName.genericException.rawValue, reason: RaisingModel.reason))
        }
    }
}

private final class RaisingModel: MLModel, @unchecked Sendable {
    static let reason = "Failed to add operation to E5 stream. E5RT: MPSGraph tensor shape is missing or has unexpected rank (expected 3, got 0) (2)"

    override func prediction(from input: MLFeatureProvider, options: MLPredictionOptions) throws -> MLFeatureProvider {
        NSException(name: .genericException, reason: Self.reason, userInfo: nil).raise()
        return input
    }
}
