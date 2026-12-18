import AudioToolbox
import AVFoundation
import Combine
import Foundation

/// Converts any PCM buffer to 24 kHz mono 16-bit little-endian samples.
public final class PCMConverter {
    public static let outputFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 24_000, channels: 1, interleaved: true)!
    let converter: AVAudioConverter

    public init?(from input: AVAudioFormat) {
        guard let c = AVAudioConverter(from: input, to: Self.outputFormat) else { return nil }
        // A discrete microphone layout (or unmapped multi-channel array, e.g.
        // VoiceProcessingIO aggregate) has no speaker positions for a mono
        // downmix. Core Audio may return full buffers of zeros in that case.
        // Take the first input channel, leaving standard layouts unchanged.
        if input.channelCount > 1,
           input.channelLayout?.layoutTag == (kAudioChannelLayoutTag_DiscreteInOrder | input.channelCount)
            || (input.channelCount > 2 && input.channelLayout == nil) {
            c.channelMap = [0]
        }
        converter = c
    }

    public func convert(_ buffer: AVAudioPCMBuffer) -> [Int16] {
        let ratio = Self.outputFormat.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 32)
        guard let out = AVAudioPCMBuffer(pcmFormat: Self.outputFormat, frameCapacity: capacity) else { return [] }
        var fed = false
        var err: NSError?
        converter.convert(to: out, error: &err) { _, status in
            if fed {
                status.pointee = .noDataNow
                return nil
            }
            fed = true
            status.pointee = .haveData
            return buffer
        }
        guard err == nil, let p = out.int16ChannelData else { return [] }
        return Array(UnsafeBufferPointer(start: p[0], count: Int(out.frameLength)))
    }
}

/// Collects samples and emits fixed-size chunks (default 40 ms at 24 kHz).
public struct PCMChunker {
    public let samplesPerChunk: Int
    var pending: [Int16] = []

    public init(chunkMs: Int = 40, sampleRate: Int = 24_000) {
        precondition((20...40).contains(chunkMs), "chunks are 20-40 ms")
        samplesPerChunk = sampleRate * chunkMs / 1000
    }

    /// Little-endian PCM16 chunks ready to send.
    public mutating func push(_ samples: [Int16]) -> [Data] {
        pending += samples
        var out: [Data] = []
        while pending.count >= samplesPerChunk {
            let chunk = pending.prefix(samplesPerChunk)
            pending.removeFirst(samplesPerChunk)
            out.append(Self.littleEndian(Array(chunk)))
        }
        return out
    }

    public mutating func flush() -> Data? {
        guard !pending.isEmpty else { return nil }
        defer { pending.removeAll() }
        return Self.littleEndian(pending)
    }

    public static func littleEndian(_ s: [Int16]) -> Data {
        var d = Data(capacity: s.count * 2)
        for v in s {
            let u = UInt16(bitPattern: v)
            d.append(UInt8(u & 0xFF))
            d.append(UInt8(u >> 8))
        }
        return d
    }
}

/// RMS level in 0...1 (dBFS -50...0 mapped linearly), drives the listening rings.
public enum AudioLevel {
    public static func rms(_ s: [Int16]) -> Double {
        guard !s.isEmpty else { return 0 }
        var sum = 0.0
        for v in s { let f = Double(v) / 32768; sum += f * f }
        return (sum / Double(s.count)).squareRoot()
    }

    public static func level(_ s: [Int16]) -> Double {
        let r = rms(s)
        guard r > 0 else { return 0 }
        let db = 20 * log10(r)
        return min(1, max(0, (db + 50) / 50))
    }
}

/// Request access without opening an audio stream.
@MainActor
public final class MicrophonePermission: ObservableObject {
    @Published public private(set) var status: AVAuthorizationStatus
    @Published public private(set) var requesting = false
    private let readStatus: () -> AVAuthorizationStatus
    private let request: () async -> Bool

    public convenience init() {
        self.init(readStatus: { MicStreamer.permission },
                  request: { await AVCaptureDevice.requestAccess(for: .audio) })
    }

    init(readStatus: @escaping () -> AVAuthorizationStatus, request: @escaping () async -> Bool) {
        self.readStatus = readStatus
        self.request = request
        status = readStatus()
    }

    public func refresh() {
        let current = readStatus()
        if current != status { status = current }
    }

    public func resolve(openSettings: () -> Void) async {
        guard !requesting else { return }
        refresh()
        guard status == .notDetermined else {
            openSettings()
            return
        }
        requesting = true
        defer { requesting = false }
        _ = await request()
        refresh()
    }
}

/// Client-side residual echo suppression while Freefall speaks. Keeps real
/// human barge-in intact and lets the caller emit zeroed PCM frames instead of
/// stopping the stream so `MicrophoneAudioWatch` never sees a stall.
public struct EchoGate: Sendable {
    public var playbackUntil: Double = 0
    public var playbackRMS: Double = 0
    public var bargeInUntil: Double = 0
    public var hardwareAECActive: Bool = false

    public init() {}

    public mutating func notePlayback(rms: Double, duration: Double, now: Double) {
        playbackUntil = max(now, playbackUntil) + duration
        playbackRMS = max(rms, playbackRMS * 0.65)
    }

    public mutating func flush() {
        playbackUntil = 0
        playbackRMS = 0
        bargeInUntil = 0
    }

    public mutating func shouldSuppress(micRMS: Double, now: Double) -> Bool {
        guard playbackUntil > 0 else { return false }
        let tail = hardwareAECActive ? 0.25 : 0.45
        if now >= playbackUntil + tail {
            flush()
            return false
        }
        if now < bargeInUntil { return false }
        let threshold = hardwareAECActive ? max(0.022, playbackRMS * 0.12) : max(0.22, playbackRMS * 1.1)
        if micRMS >= threshold {
            bargeInUntil = now + 0.6
            return false
        }
        return true
    }
}

/// The microphone stream `AppState` drives. `MicStreamer` is the real one;
/// tests substitute a fake that records calls and feeds synthetic PCM.
public protocol MicrophoneStreaming: AnyObject {
    var onChunk: ((Data) -> Void)? { get set }
    var onLevel: ((Double) -> Void)? { get set }
    var deviceID: UInt32? { get set }
    var enableVoiceProcessing: Bool { get set }
    func start() throws
    func stop()
}

extension MicrophoneStreaming {
    public var enableVoiceProcessing: Bool {
        get { false }
        set {}
    }
}

/// Microphone -> 24 kHz mono PCM16 chunks. In Live mode (`enableVoiceProcessing`),
/// shares one `AVAudioEngine` with `PCMSink` playback so macOS `VoiceProcessingIO`
/// cancels the agent's own speaker output before it reaches the mic or the model.
public final class MicStreamer: MicrophoneStreaming, PCMSink {
    var engine = AVAudioEngine()
    var converter: PCMConverter?
    var chunker = PCMChunker()
    public var onChunk: ((Data) -> Void)?
    public var onLevel: ((Double) -> Void)?
    public private(set) var running = false
    /// Core Audio device to open; nil = the system default input.
    public var deviceID: UInt32?
    public var enableVoiceProcessing = false
    public private(set) var voiceProcessingActive = false

    var clock: () -> Double = { ProcessInfo.processInfo.systemUptime }
    private let playbackFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24_000, channels: 1, interleaved: false)!
    private var playerNode: AVAudioPlayerNode?
    private lazy var fallbackPlayer = VoicePlayer()
    private let playbackLock = NSLock()
    private let gateLock = NSLock()
    var echoGate = EchoGate()

    public init() {}

    public static var permission: AVAuthorizationStatus { AVCaptureDevice.authorizationStatus(for: .audio) }

    public func start() throws {
        guard !running else { return }
        if enableVoiceProcessing {
            do {
                try startWithVoiceProcessing()
                return
            } catch {
                // Fall back to standard engine + software EchoGate if hardware VP-IO fails.
            }
        }
        try startStandard()
    }

    private func startWithVoiceProcessing() throws {
        let eng = AVAudioEngine()
        let input = eng.inputNode
        let mixer = eng.mainMixerNode
        _ = eng.outputNode
        try input.setVoiceProcessingEnabled(true)
        if #available(macOS 14.0, *) {
            input.voiceProcessingOtherAudioDuckingConfiguration = .init(
                enableAdvancedDucking: false,
                duckingLevel: .min
            )
        }
        if var id = deviceID, let unit = input.audioUnit {
            _ = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                     &id, UInt32(MemoryLayout<UInt32>.size))
        }
        let player = AVAudioPlayerNode()
        eng.attach(player)
        eng.connect(player, to: mixer, format: playbackFormat)
        let fmt = Self.voiceProcessingTapFormat(node: input.outputFormat(forBus: 0), hardware: input.inputFormat(forBus: 0))
        guard let conv = PCMConverter(from: fmt) else {
            throw NSError(domain: "freefall.audio", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cannot convert VP-IO audio format"])
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: fmt) { [weak self] buf, _ in self?.handle(buf) }
        do {
            eng.prepare()
            try eng.start()
            player.play()
        } catch {
            input.removeTap(onBus: 0)
            eng.stop()
            throw error
        }

        playbackLock.lock()
        engine = eng
        playerNode = player
        converter = conv
        voiceProcessingActive = true
        running = true
        playbackLock.unlock()

        gateLock.lock()
        echoGate.hardwareAECActive = true
        echoGate.flush()
        gateLock.unlock()
    }

    private func startStandard() throws {
        let eng = AVAudioEngine()
        let input = eng.inputNode
        if var id = deviceID, let unit = input.audioUnit {
            // A device that vanished since Settings listed it: keep the default.
            _ = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                     &id, UInt32(MemoryLayout<UInt32>.size))
        }
        let fmt = Self.tapFormat(hardware: input.inputFormat(forBus: 0), node: input.outputFormat(forBus: 0))
        let conv = PCMConverter(from: fmt)
        input.installTap(onBus: 0, bufferSize: 1024, format: fmt) { [weak self] buf, _ in self?.handle(buf) }
        do {
            try eng.start()
        } catch {
            // Left in place, this tap makes the next start install a second
            // one on bus 0, and AVAudioEngine raises an uncaught exception.
            input.removeTap(onBus: 0)
            throw error
        }

        playbackLock.lock()
        engine = eng
        playerNode = nil
        converter = conv
        voiceProcessingActive = false
        running = true
        playbackLock.unlock()

        gateLock.lock()
        echoGate.hardwareAECActive = false
        echoGate.flush()
        gateLock.unlock()
    }

    static func voiceProcessingTapFormat(node: AVAudioFormat, hardware: AVAudioFormat) -> AVAudioFormat {
        node.sampleRate > 0 && node.channelCount > 0 ? node : hardware
    }

    /// The format the microphone tap is installed with: the input hardware's
    /// own (public #1207). After a switch to the saved device, the node's
    /// output format can still carry the output device's rate (44.1 kHz with
    /// the input at 48 kHz), and installTap then raises "format mismatch" and
    /// the mic never starts. `PCMConverter` resamples either way. The node's
    /// format stays the fallback when the hardware reports none.
    static func tapFormat(hardware: AVAudioFormat, node: AVAudioFormat) -> AVAudioFormat {
        hardware.sampleRate > 0 && hardware.channelCount > 0 ? hardware : node
    }

    public func stop() {
        playbackLock.lock()
        let wasRunning = running
        if wasRunning {
            playerNode?.stop()
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            playerNode = nil
            running = false
            voiceProcessingActive = false
        }
        fallbackPlayer.stop()
        playbackLock.unlock()

        gateLock.lock()
        echoGate.hardwareAECActive = false
        echoGate.flush()
        gateLock.unlock()

        if wasRunning, let tail = chunker.flush() { onChunk?(tail) }
    }

    public func play(_ pcm: Data) {
        let n = pcm.count / 2
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: playbackFormat, frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)
        var raw = [Int16](repeating: 0, count: n)
        _ = raw.withUnsafeMutableBytes { pcm.copyBytes(to: $0) }
        var samples = [Int16](repeating: 0, count: n)
        let dst = buf.floatChannelData![0]
        for i in 0..<n {
            let s = Int16(littleEndian: raw[i])
            samples[i] = s
            dst[i] = Float(s) / 32768
        }

        let rms = AudioLevel.rms(samples)
        let dur = Double(n) / 24_000.0
        gateLock.lock()
        echoGate.notePlayback(rms: rms, duration: dur, now: clock())
        gateLock.unlock()

        playbackLock.lock()
        let useShared = running && voiceProcessingActive
        let node = playerNode
        let eng = engine
        if useShared, let node {
            if !eng.isRunning { try? eng.start() }
            if !node.isPlaying { node.play() }
            node.scheduleBuffer(buf)
        }
        playbackLock.unlock()

        if !useShared {
            fallbackPlayer.play(pcm)
        }
    }

    public func flush() {
        gateLock.lock()
        echoGate.flush()
        gateLock.unlock()

        playbackLock.lock()
        let useShared = running && voiceProcessingActive
        let node = playerNode
        if useShared, let node {
            node.stop()
            node.play()
        }
        playbackLock.unlock()

        if !useShared {
            fallbackPlayer.flush()
        }
    }

    /// Public so tests can feed generated buffers without a microphone.
    public func handle(_ buf: AVAudioPCMBuffer) {
        if converter == nil { converter = PCMConverter(from: buf.format) }
        guard var samples = converter?.convert(buf), !samples.isEmpty else { return }
        let rms = AudioLevel.rms(samples)
        gateLock.lock()
        let suppress = echoGate.shouldSuppress(micRMS: rms, now: clock())
        gateLock.unlock()

        if suppress {
            samples = [Int16](repeating: 0, count: samples.count)
            onLevel?(0)
        } else {
            onLevel?(AudioLevel.level(samples))
        }
        for c in chunker.push(samples) { onChunk?(c) }
    }
}

/// Watches whether PCM is still arriving while capture is active. Pure and
/// clock-injected so tests can drive stalls and recoveries without waiting.
/// Any PCM counts, including silence: only missing callbacks are a stall.
public struct MicrophoneAudioWatch: Equatable, Sendable {
    public static let defaultTimeout: TimeInterval = 2.0
    public let timeout: TimeInterval
    private var startedAt: TimeInterval?
    private var lastPCM: TimeInterval?
    private var warned = false

    public init(timeout: TimeInterval = Self.defaultTimeout) { self.timeout = timeout }

    public var isActive: Bool { startedAt != nil }

    public mutating func start(now: TimeInterval) {
        startedAt = now
        lastPCM = nil
        warned = false
    }

    public mutating func stop() {
        startedAt = nil
        lastPCM = nil
        warned = false
    }

    /// A PCM callback arrived. Returns true when this ends a stall that was
    /// already warned about, so the caller can clear the warning once.
    @discardableResult
    public mutating func pcm(now: TimeInterval) -> Bool {
        guard startedAt != nil else { return false }
        lastPCM = now
        let recovered = warned
        warned = false
        return recovered
    }

    /// While a warned stall goes on: seconds since the last PCM (or since
    /// capture started). nil when there is no warned stall.
    public func stalledFor(now: TimeInterval) -> TimeInterval? {
        guard let start = startedAt, warned else { return nil }
        return now - (lastPCM ?? start)
    }

    /// True once per stall, when no PCM arrived for `timeout` seconds since
    /// capture started or the last callback.
    public mutating func check(now: TimeInterval) -> Bool {
        guard let start = startedAt, !warned else { return false }
        guard now - (lastPCM ?? start) >= timeout else { return false }
        warned = true
        return true
    }
}
