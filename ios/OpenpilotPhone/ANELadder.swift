import Foundation
import CoreML

/// The unattended first-session run: from one convolution to the whole model, saved after every rung.
/// Documents/ane_ladder.txt and ane_ladder.json. A rung that took the app down is marked "crashed" and skipped
/// when the ladder is started again.
final class ANELadder {
    struct Rung: Codable {
        var id: String
        var title: String
        var status: String              // running, ok, failed, crashed
        var notes: [String] = []
        var numbers: [String: Double] = [:]
        var seconds: Double = 0
        var thermal: String = ""
    }

    struct Report: Codable {
        var started: String
        var build: String? = nil        // which build of the app wrote it
        var finished: Bool = false
        var rungs: [Rung] = []
    }

    /// What one rung writes into.
    final class Entry {
        var notes: [String] = []
        var numbers: [String: Double] = [:]
        var failed = false
        func note(_ s: String) {
            notes.append(s)
            print("ANELADDER   \(s)")
            NSLog("ANELADDER   %@", s)
        }
        func fail(_ s: String) {
            failed = true
            note(s)
        }
    }

    private let quick: Bool
    private let progress: (String) -> Void
    private var report: Report
    private let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    private var jsonURL: URL { return documents.appendingPathComponent("ane_ladder.json") }
    private var textURL: URL { return documents.appendingPathComponent("ane_ladder.txt") }

    /// `quick`: few timing runs and short searches, for the simulator in CI.
    init(fresh: Bool, quick: Bool, progress: @escaping (String) -> Void) {
        self.quick = quick
        self.progress = progress
        let now = ISO8601DateFormatter().string(from: Date())
        report = Report(started: now, build: ANELadder.build())
        let file = documents.appendingPathComponent("ane_ladder.json")
        guard let data = try? Data(contentsOf: file) else { return }
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        let decoded = try? decoder.decode(Report.self, from: data)
        if !fresh, var old = decoded, !old.finished, old.build == report.build {
            for i in old.rungs.indices where old.rungs[i].status == "running" {
                old.rungs[i].status = "crashed"
                old.rungs[i].notes.append("the app ended during this rung; it is skipped on resume")
            }
            report = old
        } else {
            // finished, unreadable or from another build: kept under another name
            let kept = documents.appendingPathComponent("ane_ladder_before.json")
            try? FileManager.default.removeItem(at: kept)
            try? FileManager.default.moveItem(at: file, to: kept)
        }
    }

    /// Modification time of the executable: changes with every build that is installed.
    private static func build() -> String {
        guard let path = Bundle.main.executablePath,
              let date = (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date else { return "?" }
        return ISO8601DateFormatter().string(from: date)
    }

    // MARK: rungs and files

    private static func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "?"
        }
    }

    private func done(_ id: String) -> Rung? {
        return report.rungs.first(where: { $0.id == id })
    }

    /// Runs `body` unless an earlier, unfinished ladder already has this rung. The file is written before (so a crash
    /// is known) and after.
    private func rung(_ id: String, _ title: String, _ body: (Entry) throws -> Void) {
        if done(id) != nil { return }
        report.rungs.append(Rung(id: id, title: title, status: "running", thermal: ANELadder.thermal()))
        save()
        print("ANELADDER rung \(id): \(title)")
        NSLog("ANELADDER rung %@: %@", id, title)
        progress("running: \(title)")
        let entry = Entry()
        let t0 = Mono.now()
        autoreleasepool {
            do {
                try body(entry)
            } catch {
                entry.fail("error: \(error)")
            }
        }
        let i = report.rungs.count - 1
        report.rungs[i].status = entry.failed ? "failed" : "ok"
        report.rungs[i].notes = entry.notes
        report.rungs[i].numbers = entry.numbers
        report.rungs[i].seconds = Mono.now() - t0
        save()
        print("ANELADDER rung \(id) \(report.rungs[i].status)")
    }

    private static let summaryColumns = ["compile_s", "load_s", "eval_median_ms", "eval_p95_ms", "max_abs", "mean_abs", "pass", "steps", "ane_pieces", "cpu_pieces"]

    private func text() -> String {
        var out = "ANE ladder, started \(report.started), \(report.finished ? "finished" : "NOT finished")\n\n"
        out += "rung | status | " + ANELadder.summaryColumns.joined(separator: " | ") + "\n"
        for r in report.rungs {
            let cells = ANELadder.summaryColumns.map { key -> String in
                guard let v = r.numbers[key] else { return "-" }
                return String(format: "%.4g", v)
            }
            out += "\(r.id) | \(r.status) | " + cells.joined(separator: " | ") + "\n"
        }
        for r in report.rungs {
            out += "\n== \(r.id): \(r.title) [\(r.status), \(String(format: "%.1f", r.seconds)) s, thermal \(r.thermal)]\n"
            for n in r.notes { out += n + "\n" }
            for key in r.numbers.keys.sorted() { out += "\(key) = \(String(format: "%.6g", r.numbers[key]!))\n" }
        }
        return out
    }

    private func save() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        do {
            try encoder.encode(report).write(to: jsonURL, options: .atomic)
            try text().write(to: textURL, atomically: true, encoding: .utf8)
        } catch {
            NSLog("ANELADDER could not save: %@", "\(error)")
        }
    }

    // MARK: measuring

    /// Times `step` (which returns pack, evaluate and unpack milliseconds): up to 200 runs after 5 warm-up runs,
    /// fewer when that would take more than a minute.
    private func time(_ e: Entry, _ step: () throws -> (Double, Double, Double)) throws {
        let wanted = quick ? 10 : 200
        let budget = quick ? 5.0 : 60.0
        var pack: [Double] = [], eval: [Double] = [], unpack: [Double] = []
        for _ in 0..<(quick ? 1 : 5) { _ = try step() }
        let t0 = Mono.now()
        while eval.count < wanted && (eval.count < 3 || Mono.now() - t0 < budget) {
            let t = try step()
            pack.append(t.0)
            eval.append(t.1)
            unpack.append(t.2)
        }
        func stats(_ v: [Double]) -> (Double, Double) {
            var copy = v
            var median = 0.0, p95 = 0.0
            ac_stats(&copy, Int32(copy.count), &median, &p95)
            return (median, p95)
        }
        e.numbers["runs"] = Double(eval.count)
        (e.numbers["eval_median_ms"], e.numbers["eval_p95_ms"]) = stats(eval)
        (e.numbers["pack_median_ms"], e.numbers["pack_p95_ms"]) = stats(pack)
        (e.numbers["unpack_median_ms"], e.numbers["unpack_p95_ms"]) = stats(unpack)
    }

    /// Both bundled 40-step sequences with the state carried, judged like the self-test. A backend so slow that a
    /// sequence would take more than a minute (a chain with much on the CPU) is cut short, and says so.
    private func sequences(_ e: Entry, _ make: () throws -> DrivingBackend) throws {
        var passAll = true
        var worstMax = 0.0, worstMean = 0.0
        var checked = 0
        let backend = try make()
        for set in [FixtureSet.synthetic, FixtureSet.real] {
            let fixtures = try Fixtures.load(set)
            backend.resetState()
            var setMax = 0.0, setMean = 0.0, bad = 0, done = 0
            let started = Mono.now()
            for i in 0..<Fixtures.steps {
                if i >= 3 && Mono.now() - started > (quick ? 10 : 60) { break }
                done += 1
                let r = try backend.step(desireIndex: i == set.desireStep ? Fixtures.desireIndex : nil) { history in
                    fixtures.withFrameBytes(i) { history.push(bytes: $0) }
                }
                var mx = 0.0, mean = 0.0
                ac_diff(r.outputs, fixtures.expectedOutputs(i), Dims.outLen, &mx, &mean)
                if !(mean < 0.05 && mx < 3.0) { bad += 1 }
                setMax = max(setMax, mx)
                setMean = max(setMean, mean)
                if i == 0 || i == Fixtures.steps - 1 { e.note(String(format: "%@ step %ld max_abs %.5f mean_abs %.5f", set.tag, i, mx, mean)) }
            }
            e.note(String(format: "%@ worst step: max_abs %.5f mean_abs %.5f, %ld of %ld steps outside the self-test limits",
                          set.tag, setMax, setMean, bad, done))
            if done < Fixtures.steps { e.note("\(set.tag) cut short after \(done) of \(Fixtures.steps) steps: too slow") }
            passAll = passAll && bad == 0
            checked += done
            worstMax = max(worstMax, setMax)
            worstMean = max(worstMean, setMean)
        }
        e.numbers["max_abs"] = worstMax
        e.numbers["mean_abs"] = worstMean
        e.numbers["pass"] = passAll ? 1 : 0             // over the steps that were checked
        e.numbers["steps"] = Double(checked)            // 80 when nothing was cut short
    }

    private func loadNumbers(_ e: Entry, _ net: ANENet) {
        guard let info = net.info else { return }
        e.numbers["compile_s"] = info.compile_s
        e.numbers["load_s"] = info.load_s
        e.numbers["compiled_before"] = Double(info.compiled_before)
        e.numbers["weights_offset"] = Double(info.weights_offset)
        e.numbers["zero_copy_states"] = Double(info.zero_copy_states)
        e.numbers["copied_states"] = Double(info.copied_states)
        e.numbers["assumed_layouts"] = Double(info.assumed_layouts)
        e.numbers["assumed_order"] = Double(info.assumed_order)
    }

    /// Opens a program, keeping everything the runner says in the rung.
    private func open(_ e: Entry, _ directory: URL, _ settings: ANESettings) throws -> ANENet {
        let log = ANELog()
        do {
            let net = try ANENet(directory: directory, settings: settings, log: log)
            e.notes += log.lines
            loadNumbers(e, net)
            return net
        } catch {
            e.notes += log.lines
            throw error
        }
    }

    /// What the small rungs found out about this device, used by every later one.
    private var settings: ANESettings {
        var s = ANESettings()
        if let order = done("io_order")?.numbers["order"] { s.order = Int32(order) }
        s.assumeLayout = done("identity")?.numbers["assume_layout"] == 1
        s.rank4 = done("state")?.numbers["rank4_needed"] == 1
        return s
    }

    private func with(_ s: ANESettings, _ change: (inout ANESettings) -> Void) -> ANESettings {
        var copy = s
        change(&copy)
        return copy
    }

    // MARK: small synthetic programs

    private func writeProgram(_ name: String, _ body: String, weights: Data? = nil) throws -> URL {
        let dir = ANEPrograms.workRoot().appendingPathComponent(name, isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        try ANEPrograms.makeDirectory(dir.appendingPathComponent("weights", isDirectory: true))
        let mil = "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, " +
            "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n" +
            "{\n" + body + "}\n"
        try mil.write(to: dir.appendingPathComponent("model.mil"), atomically: true, encoding: .utf8)
        if let w = weights { try w.write(to: dir.appendingPathComponent("weights/weight.bin")) }
        return dir
    }

    private func identityProgram() throws -> URL {
        let c = 256, w = 64
        var half = [UInt16](repeating: 0, count: c * c)
        for i in 0..<c { half[i * c + i] = ac_f32_to_f16(1) }
        var len = 0
        guard let blob = ac_weights_single(half, c * c, &len) else { throw ANEError("out of memory") }
        defer { free(blob) }
        let body = """
            func main<ios18>(tensor<fp16, [1, \(c), 1, \(w)]> x) {
                string pt = const()[name=string("pt"), val=string("valid")];
                tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];
                tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0, 0, 0, 0])];
                int32 gr = const()[name=string("gr"), val=int32(1)];
                tensor<fp16, [\(c), \(c), 1, 1]> W = const()[name=string("W"), val=tensor<fp16, [\(c), \(c), 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(64)))];
                tensor<fp16, [1, \(c), 1, \(w)]> y = conv(dilations=st, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string("y")];
            } -> (y);

        """
        return try writeProgram("probe_identity", body, weights: Data(bytes: blob, count: len))
    }

    /// Fills a net's input with ((i % m) - m/2) / 8, exact in half precision.
    private func pattern(_ buffer: UnsafeMutableBufferPointer<Float>, _ m: Int) {
        for i in 0..<buffer.count { buffer[i] = Float(i % m - m / 2) / 8 }
    }

    private func identityRung(_ e: Entry, qos: UInt32) throws {
        let program = try identityProgram()
        let known = done("identity")?.numbers["assume_layout"]
        for assume in known.map({ [$0 == 1] }) ?? [false, true] {
            e.note("-- surface layout \(assume ? "assumed (64-byte rows)" : "as the model reports it")")
            let s = with(ANESettings()) { $0.qos = qos; $0.assumeLayout = assume }
            do {
                let net = try open(e, program, s)
                e.numbers["opened"] = 1
                let x = net.input("x")!, y = net.output("y")!
                pattern(x, 17)
                _ = try net.step()
                var mx = 0.0, mean = 0.0
                ac_diff(y.baseAddress!, x.baseAddress!, x.count, &mx, &mean)
                e.numbers["max_abs"] = mx
                e.numbers["mean_abs"] = mean
                if mx != 0 {
                    e.note("the output differs from the input")
                    continue
                }
                e.numbers["assume_layout"] = assume ? 1 : 0
                try time(e) {
                    let t = try net.step()
                    return (t.packMs, t.evalMs, t.unpackMs)
                }
                return
            } catch {
                e.note("error: \(error)")
            }
        }
        e.fail("no working identity convolution: see Apple's text or the wrong values above")
    }

    /// Three inputs and two outputs whose signature order differs from their name order: which binding gives the
    /// right numbers?
    private func ioOrderRung(_ e: Entry) throws {
        let body = """
            func main<ios18>(tensor<fp16, [1, 16, 1, 64]> zeta, tensor<fp16, [1, 16, 1, 64]> alpha, tensor<fp16, [1, 16, 1, 64]> mid) {
                tensor<fp16, [1, 16, 1, 64]> out_b = sub(x=zeta, y=alpha)[name=string("out_b")];
                tensor<fp16, [1, 16, 1, 64]> out_a = add(x=mid, y=zeta)[name=string("out_a")];
            } -> (out_b, out_a);

        """
        let dir = try writeProgram("probe_order", body)
        for (label, order) in [("as the model reports", ANE_ORDER_AUTO), ("by name", ANE_ORDER_NAME), ("by signature", ANE_ORDER_SIGNATURE)] {
            let s = with(settings) { $0.order = Int32(order) }
            e.note("-- binding \(label)")
            do {
                let net = try open(e, dir, s)
                pattern(net.input("zeta")!, 13)
                pattern(net.input("alpha")!, 7)
                pattern(net.input("mid")!, 5)
                _ = try net.step()
                let z = net.input("zeta")!, a = net.input("alpha")!, m = net.input("mid")!
                let b = net.output("out_b")!, o = net.output("out_a")!
                var wrong = 0
                for i in 0..<z.count {
                    if b[i] != z[i] - a[i] { wrong += 1 }
                    if o[i] != m[i] + z[i] { wrong += 1 }
                }
                e.note("\(wrong) wrong values")
                if wrong == 0 {
                    e.numbers["order"] = Double(order)
                    return
                }
            } catch {
                e.note("error: \(error)")
            }
        }
        e.fail("no binding order gives the right values")
    }

    /// Low-rank ports and a carried state, plain and wrapped to rank 4.
    private func stateRung(_ e: Entry) throws {
        let body = """
            func main<ios18>(tensor<fp16, [8]> desire, tensor<fp16, [1, 2]> pair, tensor<fp16, [132, 1, 8]> state_s) {
                tensor<fp16, [1, 1, 1]> one = const()[name=string("one"), val=tensor<fp16, [1, 1, 1]>([1.0])];
                tensor<fp16, [8]> twice = add(x=desire, y=desire)[name=string("twice")];
                tensor<fp16, [1, 2]> pairtwice = add(x=pair, y=pair)[name=string("pairtwice")];
                tensor<fp16, [132, 1, 8]> seen = add(x=state_s, y=state_s)[name=string("seen")];
                tensor<fp16, [132, 1, 8]> next_state_s = add(x=state_s, y=one)[name=string("next_state_s")];
            } -> (twice, pairtwice, seen, next_state_s);

        """
        let program = try writeProgram("probe_state", body)
        for rank4 in [false, true] {
            e.note("-- ports \(rank4 ? "wrapped to rank 4" : "as the model has them")")
            do {
                let net = try open(e, program, with(settings) { $0.rank4 = rank4 })
                pattern(net.input("desire")!, 5)
                pattern(net.input("pair")!, 3)
                var wrong = 0
                for step in 0..<4 {
                    _ = try net.step()
                    let d = net.input("desire")!, t = net.output("twice")!, p = net.input("pair")!, q = net.output("pairtwice")!
                    for i in 0..<8 where t[i] != 2 * d[i] { wrong += 1 }
                    for i in 0..<2 where q[i] != 2 * p[i] { wrong += 1 }
                    let seen = net.output("seen")!
                    for i in 0..<seen.count where seen[i] != Float(2 * step) { wrong += 1 }
                }
                e.note("\(wrong) wrong values over 4 steps")
                if wrong == 0 {
                    e.numbers["rank4_needed"] = rank4 ? 1 : 0
                    return
                }
            } catch {
                e.note("error: \(error)")
            }
        }
        e.fail("low-rank ports or the carried state do not work")
    }

    // MARK: the model

    /// The inputs of the fixture step at which golden.bin was made.
    private func fillGolden(_ net: ANENet, _ manifest: ANEManifest) throws {
        let fixtures = try Fixtures.load(.synthetic)
        let history = FrameHistory()
        for i in 0...manifest.goldenStep { fixtures.withFrameBytes(i) { history.push(bytes: $0) } }
        if let img = net.input("img_stack") { history.fillStack(img.baseAddress!) }
        if let d = net.input("desire") {
            d.initialize(repeating: 0)
            d[manifest.goldenDesire] = 1
        }
        if let t = net.input("traffic_convention") { t[0] = 1; t[1] = 0 }
        if let a = net.input("action_t") { a[0] = ModelRunner.latActionT; a[1] = ModelRunner.longActionT }
        let state = try Data(contentsOf: ANEPrograms.resource("golden_state.bin"))
        for g in manifest.goldenInputs ?? [] {
            guard let b = net.input(g.name), b.count == g.count else { continue }
            state.withUnsafeBytes { raw in
                ac_f16_to_f32_n(raw.bindMemory(to: UInt16.self).baseAddress! + g.offset, b.baseAddress!, g.count)
            }
        }
    }

    private func pieceRung(_ e: Entry, program: String, cut: ANEManifest.Cut, manifest: ANEManifest) throws {
        var s = settings
        s.carryState = false
        let net = try open(e, ANEPrograms.piece(of: program, end: cut.end), s)
        try fillGolden(net, manifest)
        _ = try net.step()
        let golden = try Data(contentsOf: ANEPrograms.resource("golden.bin"))
        var worstAbs = 0.0, worstRel = 0.0, sumMean = 0.0, seen = 0
        for v in cut.values ?? [] {
            guard let out = net.output(v.name), out.count == v.elements else {
                e.fail("output \(v.name) is missing")
                continue
            }
            var got = [Float](repeating: 0, count: v.count)
            for k in 0..<v.count { got[k] = out[k * v.stride] }
            var want = [Float](repeating: 0, count: v.count)
            _ = want.withUnsafeMutableBytes { dst in golden.copyBytes(to: dst, from: (v.offset * 4)..<((v.offset + v.count) * 4)) }
            var mx = 0.0, mean = 0.0
            ac_diff(got, want, v.count, &mx, &mean)
            let scale = max(1.0, Double(want.map { abs($0) }.filter { $0.isFinite }.max() ?? 1))
            worstAbs = max(worstAbs, mx)
            worstRel = max(worstRel, mx / scale)
            sumMean += mean
            seen += 1
        }
        e.numbers["max_abs"] = worstAbs
        e.numbers["mean_abs"] = seen > 0 ? sumMean / Double(seen) : 0
        e.numbers["max_rel"] = worstRel
        e.numbers["pass"] = worstRel < 0.02 ? 1 : 0
        try time(e) {
            let t = try net.step()
            return (t.packMs, t.evalMs, t.unpackMs)
        }
    }

    private func wholeRung(_ e: Entry, _ name: String) throws {
        let directory = try ANEPrograms.directory(name)
        let plain = settings
        var net: ANENet? = nil
        do {
            net = try open(e, directory, plain)
        } catch {
            e.note("does not open whole: \(error)")
            let layout = "\(error)".hasPrefix("layout of")
            if layout ? !plain.assumeLayout : !plain.rank4 {
                e.note("-- again with \(layout ? "assumed layouts" : "rank-4 ports")")
                do {
                    net = try open(e, directory, with(plain) { if layout { $0.assumeLayout = true } else { $0.rank4 = true } })
                } catch {
                    e.note("does not open whole: \(error)")
                }
            }
        }
        guard let loaded = net else {
            e.fail("the whole program does not open")
            return
        }
        e.numbers["whole_ok"] = 1
        let backend = try ANEBackend(net: loaded)
        try sequences(e) { backend }
        try timeFrames(e, backend)
    }

    /// Times whole frames as the app runs them (history, image stack, packing included in pack_ms), on real frames.
    private func timeFrames(_ e: Entry, _ backend: DrivingBackend) throws {
        let fixtures = try Fixtures.load(.real)
        backend.resetState()
        var i = 0
        try time(e) {
            let r = try backend.step(desireIndex: nil) { history in
                fixtures.withFrameBytes(i % Fixtures.steps) { history.push(bytes: $0) }
            }
            i += 1
            return (r.buildMs, r.ms, r.carryMs)
        }
    }

    private func chainRung(_ e: Entry, _ name: String) throws {
        if done("identity")?.numbers["opened"] == nil {
            e.fail("not run: not even the identity convolution opens here, so there is nothing to search for")
            return
        }
        let log = ANELog()
        let net: ANENet
        do {
            net = try ANENet(chained: ANEPrograms.directory(name), budget: quick ? 20 : 420, settings: with(settings) { $0.skipWhole = true }, log: log)
        } catch {
            e.notes += log.lines.filter { !$0.hasPrefix("-[model") }
            throw error
        }
        e.notes += net.chainReport.split(separator: "\n").map(String.init)
        let pieces = net.chainPieces
        e.numbers["ane_pieces"] = Double(pieces.ane)
        e.numbers["cpu_pieces"] = Double(pieces.cpu)
        guard net.isComplete else {
            e.fail("the pieces that compile do not cover the program (see NOT COVERED / REFUSED above)")
            return
        }
        if pieces.ane == 0 {
            e.fail("no piece runs on the Neural Engine")
            return
        }
        let backend = try ANEBackend(net: net)
        try sequences(e) { backend }
        try timeFrames(e, backend)
        e.numbers["last_cpu_ms"] = backend.lastTiming.cpuMs     // part of eval_*_ms spent in CPU operations
    }

    // MARK: Core ML, for comparison

    private func coreMLRung(_ e: Entry, _ choice: ComputeChoice) throws {
        let t0 = Mono.now()
        let runner = try ModelRunner(computeUnits: choice.units)
        e.numbers["load_s"] = Mono.now() - t0
        try sequences(e) { runner }
        try timeFrames(e, runner)
    }

    /// Where Core ML itself would put each operation.
    private func computePlanRung(_ e: Entry, _ choice: ComputeChoice) throws {
        guard let url = Bundle.main.url(forResource: "driving_supercombo", withExtension: "mlmodelc") else {
            throw ModelError.modelNotFound
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = choice.units
        let done = DispatchSemaphore(value: 0)
        let plan = PlanResult()
        Task.detached {
            defer { done.signal() }
            do {
                let loaded = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
                guard case .program(let program) = loaded.modelStructure, let main = program.functions["main"] else {
                    plan.lines.append("no program structure in the compute plan")
                    return
                }
                var other: [String: Int] = [:]
                for op in main.block.operations {
                    guard let device = loaded.deviceUsage(for: op)?.preferred else {
                        plan.numbers["ops_without_device", default: 0] += 1
                        continue
                    }
                    let name: String
                    switch device {
                    case .cpu: name = "cpu"
                    case .gpu: name = "gpu"
                    case .neuralEngine: name = "neural_engine"
                    @unknown default: name = "other"
                    }
                    plan.numbers["ops_\(name)", default: 0] += 1
                    if name != "neural_engine" { other["\(op.operatorName) on \(name)", default: 0] += 1 }
                }
                for (k, v) in other.sorted(by: { $0.key < $1.key }) { plan.lines.append("\(k): \(v)") }
            } catch {
                plan.lines.append("compute plan failed: \(error)")
            }
        }
        if done.wait(timeout: .now() + 120) != .success {
            e.fail("compute plan did not arrive within 120 s")
            return
        }
        plan.lines.forEach { e.note($0) }
        e.numbers = plan.numbers
    }

    /// Filled by the task above before it signals; read after the wait.
    private final class PlanResult: @unchecked Sendable {
        var lines: [String] = []
        var numbers: [String: Double] = [:]
    }

    // MARK: the ladder

    /// Blocking and long; call from a background queue. Returns the text of the report.
    func run() -> String {
        rung("env", "device and private classes") { e in
            let p = ProcessInfo.processInfo
            var info = utsname()
            uname(&info)
            let machine = withUnsafeBytes(of: &info.machine) { raw in String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self) }
            e.note("machine \(machine), \(p.operatingSystemVersionString), \(p.processorCount) cores, \(p.physicalMemory / 1_048_576) MB, low power mode \(p.isLowPowerModeEnabled)")
            e.note(ANEProbeEnvironment(nil))
        }
        rung("identity", "one synthetic convolution (identity, 256 channels): route, compile, evaluate") { e in
            try identityRung(e, qos: 0)
        }
        rung("io_order", "three inputs and two outputs: which binding order is right") { e in try ioOrderRung(e) }
        rung("state", "rank 1 and 2 ports and a carried state") { e in try stateRung(e) }

        let manifest: ANEManifest
        do {
            manifest = try ANEPrograms.manifest()
        } catch {
            rung("manifest", "bundled programs") { e in e.fail("\(error)") }
            report.finished = true
            save()
            return text()
        }
        let first = ANEPrograms.defaultName
        if let program = manifest.programs.first(where: { $0.name == first }) {
            for (i, cut) in program.cuts.dropLast().enumerated() {
                rung("piece\(i + 1)", "\(first) up to \(cut.label) (\(cut.end) of \(program.ops) operations)") { e in
                    try pieceRung(e, program: first, cut: cut, manifest: manifest)
                }
            }
        }
        for name in ANEPrograms.names {
            rung("whole_\(name)", "whole model, program \(name)") { e in try wholeRung(e, name) }
        }
        for name in ANEPrograms.names where done("whole_\(name)")?.numbers["whole_ok"] == nil {
            rung("chain_\(name)", "program \(name) in pieces around what does not compile") { e in try chainRung(e, name) }
        }
        rung("qos", "identity convolution at QoS 9, 21 and 33") { e in
            for q: UInt32 in [9, 21, 33] {
                let sub = Entry()
                try identityRung(sub, qos: q)
                e.note("qos \(q): median \(sub.numbers["eval_median_ms"] ?? -1) ms, p95 \(sub.numbers["eval_p95_ms"] ?? -1) ms")
                e.numbers["qos\(q)_median_ms"] = sub.numbers["eval_median_ms"]
            }
        }
        for choice in ComputeChoice.allCases {
            let key = choice.rawValue.lowercased().replacingOccurrences(of: " ", with: "_")
            rung("coreml_\(key)", "Core ML, \(choice.rawValue)") { e in try coreMLRung(e, choice) }
        }
        for choice in [ComputeChoice.all, ComputeChoice.cpuAndNE] {
            let key = choice.rawValue.lowercased().replacingOccurrences(of: " ", with: "_")
            rung("plan_\(key)", "Core ML compute plan, \(choice.rawValue)") { e in try computePlanRung(e, choice) }
        }
        report.finished = true
        save()
        progress("finished")
        return text()
    }
}
