@preconcurrency import CoreML
import CoreMLExceptionCatcher
import Foundation

public enum CoreMLPredictionError: Error, Equatable, LocalizedError {
    case inputMismatch(name: String, expected: String, got: String)
    case exception(name: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .inputMismatch(let name, let expected, let got):
            return "Core ML input '\(name)' expects \(expected), got \(got)"
        case .exception(let name, let reason):
            return "Core ML raised \(name): \(reason)"
        }
    }
}

struct ExpectedModelInput: Equatable {
    enum Shape: Equatable {
        case exact([Int])
        case enumerated([[Int]])
        case ranges([ClosedRange<Int>])
    }

    let name: String
    let isMultiArray: Bool
    let shape: Shape?
    let isOptional: Bool

    init(name: String, isMultiArray: Bool = true, shape: Shape?, isOptional: Bool = false) {
        self.name = name
        self.isMultiArray = isMultiArray
        self.shape = shape
        self.isOptional = isOptional
    }

    init(_ description: MLFeatureDescription) {
        name = description.name
        isOptional = description.isOptional
        isMultiArray = description.type == .multiArray
        guard isMultiArray, let constraint = description.multiArrayConstraint else {
            shape = nil
            return
        }
        switch constraint.shapeConstraint.type {
        case .enumerated:
            shape = .enumerated(constraint.shapeConstraint.enumeratedShapes.map { $0.map(\.intValue) })
        case .range:
            shape = .ranges(
                constraint.shapeConstraint.sizeRangeForDimension.map { value in
                    let range = value.rangeValue
                    let lower = max(0, range.location)
                    let unbounded = range.length < 0 || range.length > Int.max - lower
                    return lower...(unbounded ? Int.max : lower + range.length)
                })
        default:
            let exact = constraint.shape.map(\.intValue)
            shape = exact.isEmpty ? nil : .exact(exact)
        }
    }

    static func of(_ model: MLModel) -> [ExpectedModelInput] {
        model.modelDescription.inputDescriptionsByName.values.map(ExpectedModelInput.init)
    }

    static func validate(_ provider: MLFeatureProvider, against inputs: [ExpectedModelInput]) throws {
        for input in inputs {
            try input.check(provider.featureValue(for: input.name))
        }
    }

    func check(_ value: MLFeatureValue?) throws {
        guard let value else {
            if isOptional { return }
            throw CoreMLPredictionError.inputMismatch(name: name, expected: expectation, got: "no value")
        }
        guard isMultiArray else { return }
        guard let array = value.multiArrayValue else {
            throw CoreMLPredictionError.inputMismatch(
                name: name, expected: expectation, got: "a value of type \(value.type.rawValue)")
        }
        let got = array.shape.map(\.intValue)
        guard accepts(got) else {
            throw CoreMLPredictionError.inputMismatch(name: name, expected: expectation, got: Self.describe(got))
        }
    }

    private func accepts(_ got: [Int]) -> Bool {
        switch shape {
        case nil:
            return true
        case .exact(let shape):
            return got == shape
        case .enumerated(let shapes):
            return shapes.contains(got)
        case .ranges(let ranges):
            return got.count == ranges.count && zip(got, ranges).allSatisfy { $1.contains($0) }
        }
    }

    private var expectation: String {
        switch shape {
        case nil:
            return isMultiArray ? "a multi-array" : "a value"
        case .exact(let shape):
            return Self.describe(shape)
        case .enumerated(let shapes):
            return "one of " + shapes.map(Self.describe).joined(separator: ", ")
        case .ranges(let ranges):
            return "rank \(ranges.count) within " + ranges.map { "\($0.lowerBound)...\($0.upperBound)" }.joined(separator: " × ")
        }
    }

    static func describe(_ shape: [Int]) -> String {
        "rank \(shape.count) [\(shape.map(String.init).joined(separator: ", "))]"
    }
}

extension MLModel {
    public func checkedPrediction(
        from input: MLFeatureProvider, options: MLPredictionOptions = MLPredictionOptions()
    ) throws -> MLFeatureProvider {
        try ExpectedModelInput.validate(input, against: ExpectedModelInput.of(self))
        return try catchingPrediction(from: input, options: options)
    }

    func catchingPrediction(from input: MLFeatureProvider, options: MLPredictionOptions) throws -> MLFeatureProvider {
        var error: NSError?
        guard let output = FACatchingPrediction(self, input, options, &error) else {
            guard let error else {
                throw CoreMLPredictionError.exception(name: "CoreMLNoOutput", reason: "Core ML returned no output")
            }
            guard error.domain == FACoreMLExceptionErrorDomain else { throw error }
            throw CoreMLPredictionError.exception(
                name: error.userInfo[FACoreMLExceptionNameKey] as? String ?? "NSException",
                reason: error.localizedDescription)
        }
        return output
    }
}
