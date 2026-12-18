import AVFoundation
import Testing
@testable import FreefallClient

/// Public #1207: a 48 kHz USB mic with a 44.1 kHz output device. The tap was
/// installed with the node's output format (44.1 kHz), the hardware ran at
/// 48 kHz, and installTap raised "format mismatch". Synthetic formats only:
/// no audio device, tap or permission prompt.
@Suite struct MicTapFormatTests {
    func format(_ rate: Double, _ channels: AVAudioChannelCount) throws -> AVAudioFormat {
        try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels))
    }

    @Test func theTapUsesTheInputHardwareFormat() throws {
        let hardware = try format(48_000, 1)
        let node = try format(44_100, 1)  // the output device's rate
        let tap = MicStreamer.tapFormat(hardware: hardware, node: node)
        #expect(tap.sampleRate == 48_000)
        #expect(tap == hardware)
    }

    @Test func theNodeFormatIsTheFallbackWhenTheHardwareReportsNone() throws {
        let node = try format(44_100, 1)
        #expect(MicStreamer.tapFormat(hardware: AVAudioFormat(), node: node) == node)
    }

    /// The chosen format feeds the converter: 48 kHz hardware PCM still
    /// comes out as 24 kHz mono PCM16.
    @Test(arguments: [44_100.0, 48_000.0, 96_000.0])
    func theConverterTakesTheHardwareRate(_ rate: Double) throws {
        let hardware = try format(rate, 1)
        let tap = MicStreamer.tapFormat(hardware: hardware, node: try format(44_100, 1))
        let input = try #require(AVAudioPCMBuffer(pcmFormat: tap, frameCapacity: AVAudioFrameCount(rate / 10)))
        input.frameLength = input.frameCapacity
        let data = try #require(input.floatChannelData)
        for i in 0..<Int(input.frameLength) { data[0][i] = 0.25 * sin(2 * .pi * 440 * Float(i) / Float(rate)) }
        let samples = try #require(PCMConverter(from: tap)).convert(input)
        #expect(samples.count >= 960)  // at least one 40 ms packet at 24 kHz
        #expect(AudioLevel.rms(samples) > 0.1)
    }

    @Test func voiceProcessingTapUsesNodeOutputFormatAndFallsBackToHardware() throws {
        let hardware = try format(48_000, 1)
        let processed = try format(24_000, 1)
        #expect(MicStreamer.voiceProcessingTapFormat(node: processed, hardware: hardware) == processed)
        #expect(MicStreamer.voiceProcessingTapFormat(node: AVAudioFormat(), hardware: hardware) == hardware)
    }

    @Test func echoGateSuppressesResidualBleedPreservesBargeInAndRespectsFlush() {
        var gate = EchoGate()
        func suppress(_ rms: Double, at t: Double) -> Bool {
            gate.shouldSuppress(micRMS: rms, now: t)
        }
        #expect(!suppress(0.01, at: 1.0))

        gate.hardwareAECActive = true
        gate.notePlayback(rms: 0.20, duration: 0.50, now: 10.0)
        // Residual echo suppressed during playback and 250 ms tail
        #expect(suppress(0.01, at: 10.2))
        #expect(suppress(0.015, at: 10.65))
        // After playbackUntil (10.50) + 0.25 tail = 10.75, stops suppressing
        #expect(!suppress(0.01, at: 10.80))

        // Strong human barge-in breaks through and holds for 0.6s
        gate.notePlayback(rms: 0.20, duration: 0.50, now: 20.0)
        #expect(!suppress(0.08, at: 20.1))
        #expect(!suppress(0.01, at: 20.3))

        // flush() clears suppression immediately
        gate.notePlayback(rms: 0.20, duration: 0.50, now: 30.0)
        gate.flush()
        #expect(!suppress(0.01, at: 30.05))

        // Non-AEC fallback uses wider threshold & 450 ms tail
        gate.hardwareAECActive = false
        gate.notePlayback(rms: 0.15, duration: 0.40, now: 40.0)
        #expect(suppress(0.12, at: 40.1))
        #expect(suppress(0.12, at: 40.8))
        #expect(!suppress(0.12, at: 40.9))
    }

    @Test func micStreamerZerosSuppressedChunksWhileKeepingPCMFlow() throws {
        var now = 100.0
        let mic = MicStreamer()
        mic.clock = { now }
        var chunks: [Data] = []
        var levels: [Double] = []
        mic.onChunk = { chunks.append($0) }
        mic.onLevel = { levels.append($0) }

        mic.echoGate.hardwareAECActive = false
        mic.echoGate.notePlayback(rms: 0.25, duration: 0.5, now: 100.0)

        let rate = 24_000.0
        let fmt = try format(rate, 1)
        let buf = try #require(AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: 1200))
        buf.frameLength = 1200
        let ptr = try #require(buf.floatChannelData)
        for i in 0..<1200 { ptr[0][i] = 0.05 * sin(2 * .pi * 440 * Float(i) / Float(rate)) }

        now = 100.05
        mic.handle(buf)
        #expect(!chunks.isEmpty)
        #expect(levels.last == 0)
        let allZero = chunks.allSatisfy { d in d.allSatisfy { $0 == 0 } }
        #expect(allZero)

        // After flush, normal audio passes through non-zero
        chunks.removeAll()
        levels.removeAll()
        mic.flush()
        now = 100.06
        mic.handle(buf)
        #expect(!chunks.isEmpty)
        #expect((levels.last ?? 0) > 0.1)
        #expect(chunks.contains { d in d.contains { $0 != 0 } })
    }
}
