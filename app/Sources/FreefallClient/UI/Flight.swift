import CoreGraphics
import Foundation

/// The Drop's flight from S to T: a quadratic Bezier that always arcs over
/// (up the screen) to the target of an action. Coordinates are
/// Quartz global points (Y down). Pure math, unit tested.
public struct Flight: Equatable, Sendable {
    public var start: CGPoint
    public var control: CGPoint
    public var end: CGPoint
    public var duration: Double
    public var startTime: Double
    public var style: Theme.Buddy.Style

    public init(start: CGPoint, control: CGPoint, end: CGPoint, duration: Double, startTime: Double,
                style: Theme.Buddy.Style = .drop)
    {
        self.start = start
        self.control = control
        self.end = end
        self.duration = duration
        self.startTime = startTime
        self.style = style
    }

    public static func plan(from s: CGPoint, to t: CGPoint, at time: Double,
                            style: Theme.Buddy.Style = Theme.Buddy.style) -> Flight
    {
        let dx = t.x - s.x, dy = t.y - s.y
        let d = max(0.001, hypot(dx, dy))
        let mid = CGPoint(x: (s.x + t.x) / 2, y: (s.y + t.y) / 2)
        // The two unit normals of S->T; pick the one pointing up the screen (negative Y).
        var n = CGPoint(x: -dy / d, y: dx / d)
        if n.y > 0 || (n.y == 0 && n.x > 0) { n = CGPoint(x: -n.x, y: -n.y) }
        let lift = Theme.Buddy.arcLift(d, style: style)
        let c = CGPoint(x: mid.x + n.x * lift, y: mid.y + n.y * lift)
        return Flight(start: s, control: c, end: t,
                      duration: Theme.Buddy.flightDuration(d, style: style), startTime: time, style: style)
    }

    public static func easeInOutCubic(_ u: Double) -> Double {
        u < 0.5 ? 4 * u * u * u : 1 - pow(-2 * u + 2, 3) / 2
    }

    public static func easeSkydive(_ u: Double) -> Double {
        0.65 * (1 - pow(1 - u, 3)) + 0.35 * easeInOutCubic(u)
    }

    func eased(_ u: Double) -> Double {
        style == .skydive ? Self.easeSkydive(u) : Self.easeInOutCubic(u)
    }

    /// Linear progress 0...1 at `time`.
    public func progress(at time: Double) -> Double { min(max((time - startTime) / duration, 0), 1) }
    public func finished(at time: Double) -> Bool { time >= startTime + duration }

    public func point(_ e: Double) -> CGPoint {
        let a = (1 - e) * (1 - e), b = 2 * (1 - e) * e, c = e * e
        return CGPoint(x: a * start.x + b * control.x + c * end.x, y: a * start.y + b * control.y + c * end.y)
    }

    public func tangent(_ e: Double) -> CGPoint {
        CGPoint(x: 2 * (1 - e) * (control.x - start.x) + 2 * e * (end.x - control.x),
                y: 2 * (1 - e) * (control.y - start.y) + 2 * e * (end.y - control.y))
    }

    /// Position, tilt (degrees) and scale of the cursor at `time`.
    public func pose(at time: Double) -> (point: CGPoint, tilt: Double, scale: Double) {
        let u = progress(at: time)
        let e = eased(u)
        let tan = tangent(e)
        // Rotate toward travel; the tip points up-left (-135 deg) at rest.
        var angle = atan2(tan.y, tan.x) * 180 / .pi + 135
        while angle > 180 { angle -= 360 }
        while angle < -180 { angle += 360 }
        let w = sin(.pi * u)
        let maxTilt = Theme.Buddy.maxTilt(for: style)
        let tilt = max(-maxTilt, min(maxTilt, angle * w))
        let scaleBump = style == .skydive ? 0.04 : 0.12
        return (point(e), tilt, 1 + scaleBump * w)
    }

    /// Trail samples behind the cursor: (point, diameter, opacity), newest first.
    public func trail(at time: Double) -> [(CGPoint, CGFloat, Double)] {
        guard !finished(at: time) else { return [] }
        var out: [(CGPoint, CGFloat, Double)] = []
        let n = style == .skydive ? 8 : Theme.Buddy.trailSamples
        let step = style == .skydive ? 0.012 : Theme.Buddy.trailStep
        let maxDiameter: CGFloat = style == .skydive ? 4.5 : 7.0
        let maxAlpha: Double = style == .skydive ? 0.32 : 0.45
        for i in 1...n {
            let t = time - Double(i) * step
            guard t > startTime else { break }
            let k = Double(i - 1) / Double(n - 1)
            out.append((point(eased(progress(at: t))), maxDiameter - (maxDiameter - 1) * CGFloat(k), maxAlpha * (1 - k)))
        }
        return out
    }
}
