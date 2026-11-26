#if TTS
import Foundation
import XCTest

@testable import FluidAudio

final class JoinedLexiconAssetCacheTests: XCTestCase {

    private func lexiconDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("lexicon-cache-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let payload = """
            {"lower": {"hello": ["h", "ə", "l", "ˈO"], "gone": ["ɡ", "X", "n"]},
             "caseSensitive": {"AI": ["ˈA", "I"]}}
            """
        try Data(payload.utf8).write(to: directory.appendingPathComponent("us_lexicon_cache.json"))
        return directory
    }

    private let allowed: Set<String> = ["h", "ə", "l", "ˈO", "ɡ", "n", "ˈA", "I"]

    func testJoinedLexiconsMatchTheTokensJoinedPerWord() async throws {
        let directory = try lexiconDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokens = LexiconAssetCache()
        try await tokens.ensureLoaded(kokoroDirectory: directory, allowedTokens: allowed)
        let joined = JoinedLexiconAssetCache()
        try await joined.ensureLoaded(kokoroDirectory: directory, allowedTokens: allowed)

        let expected = await tokens.lexicons()
        let maps = await joined.lexicons()
        XCTAssertEqual(maps.word, expected.word.mapValues { $0.joined() })
        XCTAssertEqual(maps.caseSensitive, expected.caseSensitive.mapValues { $0.joined() })
        XCTAssertEqual(maps.word["gone"], "ɡn")
    }

    func testUnloadingReleasesTheMapsUntilTheNextLoad() async throws {
        let directory = try lexiconDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let cache = JoinedLexiconAssetCache()
        try await cache.ensureLoaded(kokoroDirectory: directory, allowedTokens: allowed)
        await cache.unload()
        let unloaded = await cache.lexicons()
        XCTAssertTrue(unloaded.word.isEmpty)
        XCTAssertTrue(unloaded.caseSensitive.isEmpty)
        try await cache.ensureLoaded(kokoroDirectory: directory, allowedTokens: allowed)
        let reloaded = await cache.lexicons()
        XCTAssertEqual(reloaded.word["hello"], "həlˈO")
    }
}
#endif
