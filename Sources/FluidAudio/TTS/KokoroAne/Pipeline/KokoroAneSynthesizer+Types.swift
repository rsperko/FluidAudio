#if TTS
import Foundation

/// Per-stage wall-clock timings (milliseconds) for one synthesis call. A
/// stage the empty step result check ran again reports both runs.
public struct KokoroAneStageTimings: Sendable, Equatable {
    public var albert: Double = 0
    public var postAlbert: Double = 0
    public var alignment: Double = 0
    public var prosody: Double = 0
    public var noise: Double = 0
    public var vocoder: Double = 0
    public var tail: Double = 0

    /// ANE-v3 native source/STFT time; zero for legacy calls.
    public var nativeSource: Double = 0
    /// ANE-v3 masked decoder time; zero on the original vocoder path.
    public var decoder: Double = 0
    /// ANE-v3 generator time: the fused GPU SourceGenerator, or the folded ANE generator with its
    /// input folding and host iSTFT tail; zero on the original vocoder path.
    public var generator: Double = 0

    /// Sum of all stages, in milliseconds. On v3 the native source runs beside the decoder and, in a
    /// chunked text request, one chunk's front stages beside the previous chunk's decode; each stage
    /// counts its own time, so the sum can exceed the wall time.
    public var totalMs: Double {
        albert + postAlbert + alignment + prosody + noise + vocoder + tail + nativeSource + decoder + generator
    }

    public init() {}

    /// Accumulate another call's per-stage timings into this one — used when
    /// a long prompt is synthesized in several chunks (issue #712).
    mutating func add(_ other: KokoroAneStageTimings) {
        albert += other.albert
        postAlbert += other.postAlbert
        alignment += other.alignment
        prosody += other.prosody
        noise += other.noise
        vocoder += other.vocoder
        tail += other.tail
        nativeSource += other.nativeSource
        decoder += other.decoder
        generator += other.generator
    }
}

/// Detailed result of a `KokoroAneManager.synthesizeDetailed` call.
public struct KokoroAneSynthesisResult: Sendable {
    /// 24 kHz mono fp32 PCM samples (raw, not WAV-wrapped).
    public let samples: [Float]
    /// Sample rate (24,000 Hz for the laishere chain).
    public let sampleRate: Int
    /// `T_enc` — phoneme tokens including BOS/EOS.
    public let encoderTokens: Int
    /// `T_a` — acoustic frames produced by PostAlbert / Alignment.
    public let acousticFrames: Int
    /// Token ids passed to the Kokoro chain, including BOS/EOS.
    ///
    /// Indices align one-to-one with ``predictedDurations``. When the text API
    /// chunks long input, this is the per-chunk ids concatenated in order, so
    /// each chunk contributes its own BOS/EOS pair.
    public let inputIds: [Int32]
    /// PostAlbert `pred_dur`: acoustic-frame counts for each input token,
    /// after any ``KokoroAneManager/setPunctuationPauses(_:)`` override.
    ///
    /// Kokoro uses these exact durations to build the alignment consumed by
    /// the downstream prosody/vocoder stages. Exposing them lets callers
    /// derive token/word timestamps without re-aligning the synthesized audio.
    public let predictedDurations: [Int32]
    /// Text after written-form normalization, as handed to the G2P frontend
    /// (`"$45"` → `"forty five dollars"`). Lets callers align display words to
    /// the spoken words behind ``inputIds`` / ``predictedDurations`` without
    /// re-running normalization (issue #943).
    ///
    /// `nil` whenever the input was treated as phonemes rather than text:
    /// `synthesizeFromPhonemesDetailed`, Japanese pre-computed IPA, or a
    /// Mandarin string with no Hanzi (bopomofo passthrough). The Mandarin and
    /// Japanese G2P pipelines apply further internal folding (digit readings,
    /// punctuation width, NFKC) before tokenizing this string.
    public internal(set) var normalizedText: String?
    /// Phoneme string handed to the vocab encoder. ``inputIds`` is this string
    /// with characters missing from `vocab.json` dropped and BOS/EOS added, so
    /// the two lengths differ when the string carries out-of-vocab scalars.
    /// For chunked text input this is the full resolved string; the chunks
    /// drop the whitespace at each split and add one BOS/EOS pair per chunk.
    public internal(set) var phonemes: String
    /// Per-stage timings.
    public let timings: KokoroAneStageTimings

    /// What the empty-output check found after PostAlbert and Alignment.
    /// `nil` on the ANE-v3 pipeline, which this check does not cover.
    public let stepCheck: KokoroAneStepCheck?

    /// True when every synthesized chunk used the ANE-v3 fast vocoder: the masked decoder with the
    /// GPU SourceGenerator, or, on a Metal-free routing, with the folded ANE generator.
    public let usedFastVocoder: Bool

    /// Convenience: audio duration in seconds.
    public var durationSeconds: Double {
        Double(samples.count) / Double(sampleRate)
    }

    public init(
        samples: [Float],
        sampleRate: Int,
        encoderTokens: Int,
        acousticFrames: Int,
        timings: KokoroAneStageTimings,
        inputIds: [Int32] = [],
        predictedDurations: [Int32] = [],
        normalizedText: String? = nil,
        phonemes: String = "",
        usedFastVocoder: Bool = false,
        stepCheck: KokoroAneStepCheck? = nil
    ) {
        self.samples = samples
        self.sampleRate = sampleRate
        self.encoderTokens = encoderTokens
        self.acousticFrames = acousticFrames
        self.inputIds = inputIds
        self.predictedDurations = predictedDurations
        self.normalizedText = normalizedText
        self.phonemes = phonemes
        self.timings = timings
        self.usedFastVocoder = usedFastVocoder
        self.stepCheck = stepCheck
    }

    /// This result less its leading silent acoustic frames (frame RMS below
    /// `threshold`, -60 dBFS by default), at most the BOS token's frames.
    ///
    /// Every pass starts with Kokoro's utterance-initial silence: 12–13 of the
    /// 13–16 BOS frames (about 300 ms) hold nothing above -60 dBFS, and the first
    /// word starts inside the last one to three. A single pass has no such gap
    /// between sentences, so when v3 renders a text one sentence per pass the
    /// joins carried 790 ms of pause against the single pass's 360–485 ms. Dropping
    /// the silence brings them to 455–495 ms. The frames come off the BOS duration, so
    /// `samples`, `acousticFrames` and `predictedDurations` stay consistent. The
    /// CPU-route iSTFT sometimes writes a faint burst (-48 dBFS) into its first
    /// hop, so a first frame below `burstCeiling` (-40 dBFS) is dropped whenever
    /// the second is silent; a first frame at or above it is speech and is kept,
    /// whatever follows.
    func droppingLeadingSilence(threshold: Float = 1e-3, burstCeiling: Float = 1e-2) -> KokoroAneSynthesisResult {
        guard acousticFrames > 0, samples.count % acousticFrames == 0, let bos = predictedDurations.first else {
            return self
        }
        let samplesPerFrame = samples.count / acousticFrames
        let cap = min(Int(bos), acousticFrames)
        func level(_ frame: Int) -> Float {
            let start = frame * samplesPerFrame
            let energy = samples[start..<(start + samplesPerFrame)].reduce(Float(0)) { $0 + $1 * $1 }
            return (energy / Float(samplesPerFrame)).squareRoot()
        }
        func silent(_ frame: Int) -> Bool { level(frame) < threshold }
        var dropped = 0
        while dropped < cap,
            dropped == 0 && cap > 1 ? silent(0) || (level(0) < burstCeiling && silent(1)) : silent(dropped)
        {
            dropped += 1
        }
        guard dropped > 0 else { return self }
        var durations = predictedDurations
        durations[0] -= Int32(dropped)
        return KokoroAneSynthesisResult(
            samples: Array(samples[(dropped * samplesPerFrame)...]), sampleRate: sampleRate,
            encoderTokens: encoderTokens, acousticFrames: acousticFrames - dropped, timings: timings,
            inputIds: inputIds, predictedDurations: durations, normalizedText: normalizedText, phonemes: phonemes,
            usedFastVocoder: usedFastVocoder, stepCheck: stepCheck)
    }

    /// Join per-chunk results in order: samples, ids and durations are
    /// concatenated; token/frame counts and stage timings are summed. Level is
    /// left untouched (no per-chunk normalization). Text fields are left empty
    /// for the caller to set.
    static func concatenating(_ parts: [KokoroAneSynthesisResult]) -> KokoroAneSynthesisResult {
        var timings = KokoroAneStageTimings()
        for part in parts { timings.add(part.timings) }
        return KokoroAneSynthesisResult(
            samples: parts.flatMap(\.samples),
            sampleRate: parts.first?.sampleRate ?? KokoroAneConstants.sampleRate,
            encoderTokens: parts.reduce(0) { $0 + $1.encoderTokens },
            acousticFrames: parts.reduce(0) { $0 + $1.acousticFrames },
            timings: timings,
            inputIds: parts.flatMap(\.inputIds),
            predictedDurations: parts.flatMap(\.predictedDurations),
            usedFastVocoder: !parts.isEmpty && parts.allSatisfy(\.usedFastVocoder),
            stepCheck: KokoroAneStepCheck.combined(parts.compactMap(\.stepCheck))
        )
    }
}

/// What the empty-output check found after PostAlbert and Alignment.
///
/// Garbled renders reported in the field, while both stages ran on the
/// Neural Engine, match one of them handing back outputs that are entirely
/// zeros: zeroing those outputs renders speech of the right length that
/// cannot be understood. The shipped presets now run PostAlbert on the CPU
/// and Alignment is copied natively; the check still covers both. The check counts exact zeros in `d`, `t_en`, `en` and `asr`
/// (a whole output holds at most 0.3%). When an output is more than half
/// zeros, the stage's outputs are read again through the locked read where
/// that read can copy them, then the stage is run again with the same
/// inputs, and only then does synthesis throw
/// ``KokoroAneError/emptyStageOutput(_:)``.
///
/// The value carries no text, so it can be recorded or counted as is.
public struct KokoroAneStepCheck: Sendable, Hashable {
    /// How the render ended up, from least to most severe.
    public enum Outcome: Int, Sendable, Hashable, Comparable, CaseIterable {
        /// Every checked output was whole on the first read.
        case notNeeded
        /// Reading the same output again returned it whole.
        case fixedByReread
        /// Running the stage again with the same inputs returned it whole.
        case fixedByRerun
        /// The stage stayed empty, so synthesis threw instead of rendering.
        case fellBack

        public static func < (lhs: Outcome, rhs: Outcome) -> Bool { lhs.rawValue < rhs.rawValue }
    }

    /// The stage whose outputs are checked.
    public enum Step: Sendable, Hashable, CaseIterable {
        case postAlbert
        case alignment

        /// The checked outputs, first and second.
        public var outputs: [Output] {
            switch self {
            case .postAlbert: return [.d, .tEn]
            case .alignment: return [.en, .asr]
            }
        }

        var stage: KokoroAneStage {
            switch self {
            case .postAlbert: return .postAlbert
            case .alignment: return .alignment
            }
        }
    }

    /// A checked stage output.
    public enum Output: Sendable, Hashable, CaseIterable {
        case d
        case tEn
        case en
        case asr

        var key: String {
            switch self {
            case .d: return "d"
            case .tEn: return "t_en"
            case .en: return "en"
            case .asr: return "asr"
            }
        }
    }

    /// Which of a stage's outputs came back empty.
    public enum Shape: Sendable, Hashable, CaseIterable {
        /// Both outputs: `d` and `t_en`, or `en` and `asr`. Rhythm and pitch
        /// are lost along with the words.
        case a
        /// The second output alone: `t_en` or `asr`. Pauses survive, words do not.
        case b
        /// The first output alone: `d` or `en`. Not seen so far.
        case firstOutputOnly
    }

    public let outcome: Outcome
    /// The stage that came back empty; `nil` when the check was not needed.
    public let step: Step?
    /// The outputs of ``step`` that came back empty on the first read.
    public let outputs: Set<Output>
    /// The highest share of exact zeros among the checked outputs on the
    /// first read, from 0 to 1.
    public let zeroShare: Double

    public init(outcome: Outcome, step: Step?, outputs: Set<Output>, zeroShare: Double) {
        self.outcome = outcome
        self.step = step
        self.outputs = outputs
        self.zeroShare = zeroShare
    }

    public static func notNeeded(zeroShare: Double) -> KokoroAneStepCheck {
        KokoroAneStepCheck(outcome: .notNeeded, step: nil, outputs: [], zeroShare: zeroShare)
    }

    public var shape: Shape? {
        guard let step, !outputs.isEmpty else { return nil }
        let (first, second) = (step.outputs[0], step.outputs[1])
        switch (outputs.contains(first), outputs.contains(second)) {
        case (true, true): return .a
        case (false, true): return .b
        default: return .firstOutputOnly
        }
    }

    /// One check for several: the first of the most severe, or, when none was
    /// needed, the highest zero share seen. `nil` when there is nothing to combine.
    public static func combined(_ checks: [KokoroAneStepCheck]) -> KokoroAneStepCheck? {
        guard let worst = checks.map(\.outcome).max() else { return nil }
        guard worst == .notNeeded else { return checks.first { $0.outcome == worst } }
        return .notNeeded(zeroShare: checks.map(\.zeroShare).max() ?? 0)
    }
}

/// One of the 7 stages in the laishere chain.
public enum KokoroAneStage: String, CaseIterable, Sendable {
    case albert
    case postAlbert
    case alignment
    case prosody
    case noise
    case vocoder
    case tail

    /// `.mlmodelc` filename on disk and on HuggingFace.
    public var bundleName: String {
        switch self {
        case .albert: return "KokoroAlbert.mlmodelc"
        case .postAlbert: return "KokoroPostAlbert.mlmodelc"
        case .alignment: return "KokoroAlignment.mlmodelc"
        case .prosody: return "KokoroProsody_v2.mlmodelc"  // v2: fp32 compute (long-utterance onset fix, #947)
        case .noise: return "KokoroNoise_v2.mlmodelc"  // v2: atan2 phase-correction (HF-noise fix)
        case .vocoder: return "KokoroVocoder.mlmodelc"
        case .tail: return "KokoroTail_v2.mlmodelc"  // v2: COLA-normalized iSTFT (level fix, #852)
        }
    }
}
#endif
