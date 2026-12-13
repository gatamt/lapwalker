// Draws the app's icon: a light spiral on a dark rounded square, 1024 x 1024 pixels.
//
//   xcrun swiftc make_icon.swift -o make_icon && ./make_icon AppIcon.png
//
// build_app.sh runs it and turns the picture into the sizes macOS wants. CoreGraphics only, nothing to install.
import AppKit

let size = 1024
let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "AppIcon.png"
let space = CGColorSpace(name: CGColorSpace.sRGB)!
let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!

// the plate: macOS's icon grid leaves a margin of about 10 % around a square with rounded corners
let margin = 100.0, side = Double(size) - 2 * margin
let plate = CGPath(roundedRect: CGRect(x: margin, y: margin, width: side, height: side), cornerWidth: 185, cornerHeight: 185, transform: nil)
ctx.addPath(plate)
ctx.clip()
let gradient = CGGradient(colorsSpace: space, colors: [CGColor(srgbRed: 0.13, green: 0.17, blue: 0.24, alpha: 1),
                                                       CGColor(srgbRed: 0.05, green: 0.07, blue: 0.10, alpha: 1)] as CFArray,
                          locations: [0, 1])!
ctx.drawLinearGradient(gradient, start: CGPoint(x: 0, y: Double(size) - margin), end: CGPoint(x: 0, y: margin), options: [])

// the spiral: an Archimedean spiral of three and a half turns, thicker towards the outside
let centre = CGPoint(x: Double(size) / 2, y: Double(size) / 2)
let turns = 3.5, inner = 34.0, outer = 300.0
let points = 1400
var previous = centre
for i in 0...points {
    let t = Double(i) / Double(points)
    let angle = t * turns * 2 * Double.pi
    let radius = inner + (outer - inner) * t
    let p = CGPoint(x: centre.x + radius * cos(angle), y: centre.y + radius * sin(angle))
    if i > 0 {
        ctx.setStrokeColor(CGColor(srgbRed: 0.55 + 0.30 * t, green: 0.78 + 0.12 * t, blue: 1.0, alpha: 1))
        ctx.setLineWidth(10 + 26 * t)
        ctx.setLineCap(.round)
        ctx.move(to: previous)
        ctx.addLine(to: p)
        ctx.strokePath()
    }
    previous = p
}
ctx.setFillColor(CGColor(srgbRed: 0.55, green: 0.78, blue: 1.0, alpha: 1))
ctx.fillEllipse(in: CGRect(x: centre.x - 22, y: centre.y - 22, width: 44, height: 44))

let image = ctx.makeImage()!
let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])!
try! png.write(to: URL(fileURLWithPath: out))
