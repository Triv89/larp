"""Measure the register use of translated compute programs with AMD's Radeon GPU Analyzer (RGA),
and compare two translator builds as a Markdown table."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
# The root signatures `--rs` picks from; the first is the default.
RS_FILES = {"generic": HERE / "rs.hlsl", "extended": HERE / "rs-ext.hlsl"}
# The macro in each of them that holds the root signature.
RS_MACRO = "RS"

HASH = re.compile(r"[0-9a-f]{16}")
# LARP_SHADER_SAVE: "<hash>.<stage>.dxil", the stage as larp-gpu names it.
SAVED = re.compile(r"([0-9a-f]{16})\.([a-z]+)\.dxil")
# LARP_EMIT_DUMP (larp translate --list): the program's label with every other character made "_", its last
# 100 characters kept: "..._#<hash>_~<code8>_<HwStage>" becomes "..._<hash>__<code8>_<HwStage>.dxil".
DUMPED = re.compile(r".*_([0-9a-f]{16})__[0-9a-f]{8}_([A-Z][a-z])\.dxil")
DUMP_STAGES = {"Cs": "compute", "Vs": "vertex", "Ps": "pixel", "Ms": "mesh"}
# RGA compiles a graphics stage only as part of a pipeline (--gpso and the other stages), so only compute runs.
MEASURED_STAGE = "compute"

# Result field: the column of RGA's analysis CSV it is read from.
ANALYSIS = {
    "vgprs": "USED_VGPRs",
    "sgprs": "USED_SGPRs",
    "scratch_bytes": "SCRATCH_MEM",
    "vgpr_spills": "VGPR_SPILLS",
    "sgpr_spills": "SGPR_SPILLS",
    "lds_bytes": "USED_LDS_BYTES",
    "isa_bytes": "ISA_SIZE",
}
# Result field: the key of the compute hardware stage in the ELF's PAL metadata that must agree with it.
PAL_CHECKED = {"vgprs": ".vgpr_count", "sgprs": ".sgpr_count", "scratch_bytes": ".scratch_memory_size"}
FIELDS = ["hash", "stage", "target", "status", "wave_size", *ANALYSIS, "dxil_sha256", "dxil_bytes", "error",
          "command"]

ELF_NOTE = 7  # SHT_NOTE
NT_AMDGPU_METADATA = 32


def read_hashes(text):
    """The 16-hex-digit program hashes in `text`, in order and once each: separated by spaces, commas or
    lines, with `#` starting a comment."""
    hashes = []
    for number, line in enumerate(text.splitlines(), 1):
        for word in re.split(r"[\s,]+", line.split("#", 1)[0]):
            if not word:
                continue
            if not HASH.fullmatch(word.lower()):
                raise ValueError(f"line {number}: {word!r} is not a 16-hex-digit program hash")
            if word.lower() not in hashes:
                hashes.append(word.lower())
    return hashes


def index_programs(names, hashes):
    """For each wanted hash, the (stage, file name) pairs among `names` that hold a translation of it."""
    wanted = set(hashes)
    found = {h: [] for h in hashes}
    for name in names:
        saved = SAVED.fullmatch(name)
        dumped = None if saved else DUMPED.fullmatch(name)
        if saved and saved[1] in wanted:
            found[saved[1]].append((saved[2], name))
        elif dumped and dumped[1] in wanted:
            found[dumped[1]].append((DUMP_STAGES.get(dumped[2], dumped[2].lower()), name))
    return {h: sorted(found[h]) for h in hashes}


def parse_version(text):
    """RGA's version number from its `--version` output."""
    match = re.search(r"Version:\s*(\d+(?:\.\d+)+)", text)
    if not match:
        raise ValueError(f"no version number in RGA's --version output: {text.strip()[:200]!r}")
    return match[1]


def parse_targets(text):
    """The target names `rga -s dx12 -l` lists, e.g. "gfx1200 (RDNA4)" followed by indented product names."""
    return re.findall(r"^(gfx[0-9a-z]+)\s*\(", text, re.MULTILINE)


def parse_analysis(text, target):
    """The register figures of `target` from RGA's analysis CSV, keyed by result field."""
    rows = [r for r in csv.DictReader(text.splitlines()) if (r.get("DEVICE") or "").strip() == target]
    if len(rows) != 1:
        raise ValueError(f"expected one {target} row in RGA's analysis, found {len(rows)}")
    figures = {}
    for field, column in ANALYSIS.items():
        value = (rows[0].get(column) or "").strip()
        if not re.fullmatch(r"\d+", value):
            raise ValueError(f"RGA's analysis has no number in column {column} (got {value!r})")
        figures[field] = int(value)
    return figures


def unpack(data, at=0):
    """One MessagePack value at `at` (the subset PAL metadata uses: no ext types); the value and the
    offset after it."""
    try:
        kind = data[at]
        at += 1
        if kind <= 0x7F:
            return kind, at
        if kind >= 0xE0:
            return kind - 0x100, at
        if 0x80 <= kind <= 0x8F:
            return _collection(data, at, kind & 0x0F, dict)
        if 0x90 <= kind <= 0x9F:
            return _collection(data, at, kind & 0x0F, list)
        if 0xA0 <= kind <= 0xBF:
            return _text(data, at, kind & 0x1F)
        if kind in (0xC0, 0xC2, 0xC3):
            return {0xC0: None, 0xC2: False, 0xC3: True}[kind], at
        scalars = {0xCA: ">f", 0xCB: ">d", 0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q",
                   0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}
        if kind in scalars:
            return struct.unpack_from(scalars[kind], data, at)[0], at + struct.calcsize(scalars[kind])
        # Length prefix, then what follows it.
        sized = {0xD9: (">B", "str"), 0xDA: (">H", "str"), 0xDB: (">I", "str"),
                 0xC4: (">B", "bin"), 0xC5: (">H", "bin"), 0xC6: (">I", "bin"),
                 0xDC: (">H", list), 0xDD: (">I", list), 0xDE: (">H", dict), 0xDF: (">I", dict)}
        if kind not in sized:
            raise ValueError(f"MessagePack type {kind:#04x} at offset {at - 1} is not supported")
        prefix, what = sized[kind]
        count = struct.unpack_from(prefix, data, at)[0]
        at += struct.calcsize(prefix)
        if what == "str":
            return _text(data, at, count)
        if what == "bin":
            if at + count > len(data):
                raise IndexError
            return bytes(data[at:at + count]), at + count
        return _collection(data, at, count, what)
    except (IndexError, struct.error):
        raise ValueError("MessagePack data ends inside a value") from None


def _text(data, at, count):
    if at + count > len(data):
        raise IndexError
    return bytes(data[at:at + count]).decode("utf-8"), at + count


def _collection(data, at, count, kind):
    items = []
    for _ in range(count * (2 if kind is dict else 1)):
        item, at = unpack(data, at)
        items.append(item)
    return (dict(zip(items[::2], items[1::2])) if kind is dict else items), at


def amdgpu_metadata(elf):
    """The decoded AMDGPU metadata note (PAL metadata) of a little-endian ELF64 code object."""
    if elf[:4] != b"\x7fELF" or len(elf) < 0x40 or elf[4] != 2 or elf[5] != 1:
        raise ValueError("not a little-endian ELF64 file")
    try:
        (shoff,) = struct.unpack_from("<Q", elf, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", elf, 0x3A)
        for index in range(shnum):
            header = shoff + index * shentsize
            if struct.unpack_from("<I", elf, header + 4)[0] != ELF_NOTE:
                continue
            offset, size = struct.unpack_from("<QQ", elf, header + 0x18)
            at, end = offset, offset + size
            while at + 12 <= end:
                namesz, descsz, kind = struct.unpack_from("<III", elf, at)
                name = elf[at + 12:at + 12 + namesz].rstrip(b"\0")
                desc = at + 12 + (namesz + 3) // 4 * 4
                if name == b"AMDGPU" and kind == NT_AMDGPU_METADATA:
                    return unpack(elf[desc:desc + descsz])[0]
                at = desc + (descsz + 3) // 4 * 4
    except struct.error:
        raise ValueError("the ELF file ends inside a header") from None
    raise ValueError("the ELF file has no AMDGPU metadata note")


def compute_stage(metadata):
    """The compute hardware stage's entry in PAL metadata."""
    try:
        return metadata["amdpal.pipelines"][0][".hardware_stages"][".cs"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("the PAL metadata has no compute hardware stage") from None


def wave_and_check(elf, figures):
    """The compute stage's wave size from the ELF's PAL metadata, after checking that the metadata gives
    the same register and scratch figures as RGA's analysis."""
    stage = compute_stage(amdgpu_metadata(elf))
    for field, key in PAL_CHECKED.items():
        if stage.get(key) != figures[field]:
            raise ValueError(f"RGA's analysis gives {field} {figures[field]}, the ELF's PAL metadata "
                             f"{key} {stage.get(key)}")
    wave = stage.get(".wavefront_size")
    if wave not in (32, 64):
        raise ValueError(f"the PAL metadata gives wavefront size {wave!r}")
    return wave


def rga_command(rga, target, dxil, rs_bin, elf, analysis, offline):
    """RGA's command line for one compute program on one target."""
    command = [str(rga), "-s", "dx12", "-c", target, "--cs-blob", str(dxil), "--rs-bin", str(rs_bin),
               "-b", str(elf), "-a", str(analysis)]
    return command + ["--offline"] if offline else command


def rga_outputs(elf, analysis, target):
    """Where RGA writes the ELF and the analysis it is given as `elf` and `analysis` for one target:
    beside them, "<target>_" before the name and "_comp" after the analysis's stem."""
    return (elf.with_name(f"{target}_{elf.name}"),
            analysis.with_name(f"{target}_{analysis.stem}_comp{analysis.suffix}"))


def rga_error(output):
    """RGA's own error lines from its output, else its last line. RGA exits 0 when a compile fails."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    errors = [line for line in lines if line.lower().startswith("error")]
    return " ".join(errors) if errors else (lines[-1] if lines else "no output")


def measure(rga, target, dxil, rs_bin, folder, offline, invoke):
    """Run RGA on one compute program for one target into `folder`; the result fields it fills."""
    name = dxil.name.split(".", 1)[0]
    elf_arg, analysis_arg = folder / f"{name}.elf", folder / f"{name}.csv"
    command = rga_command(rga, target, dxil, rs_bin, elf_arg, analysis_arg, offline)
    output = invoke(command)
    log = folder / f"{target}_{name}.log"
    log.write_text(output, encoding="utf-8")
    elf, analysis = rga_outputs(elf_arg, analysis_arg, target)
    row = {"command": command}
    if not analysis.is_file() or not elf.is_file():
        return {**row, "status": "failed", "error": f"RGA wrote no analysis or ELF: {rga_error(output)} (log: {log})"}
    try:
        figures = parse_analysis(analysis.read_text(encoding="utf-8-sig"), target)
        wave = wave_and_check(elf.read_bytes(), figures)
    except ValueError as exc:
        return {**row, "status": "failed", "error": f"{exc} ({analysis}, {elf})"}
    return {**row, **figures, "status": "ok", "wave_size": wave}


def bench(programs, targets, rga, rs_bin, work, offline, invoke):
    """One result row per wanted program and target. `programs` maps a hash to its (stage, path) files."""
    rows = []
    for program, files in programs.items():
        compute = [path for stage, path in files if stage == MEASURED_STAGE]
        for target in targets:
            row = {"hash": program, "target": target}
            if not files:
                rows.append({**row, "status": "missing", "error": "no translated program with this hash"})
            elif len(compute) > 1:
                rows.append({**row, "stage": MEASURED_STAGE, "status": "failed",
                             "error": "more than one compute file: " + ", ".join(p.name for p in compute)})
            elif not compute:
                rows.append({**row, "stage": ",".join(stage for stage, _ in files), "status": "skipped",
                             "error": "not a compute program; RGA needs a whole graphics pipeline for it"})
            else:
                data = compute[0].read_bytes()
                folder = work / program
                folder.mkdir(exist_ok=True)
                rows.append({**row, "stage": MEASURED_STAGE, "dxil_sha256": hashlib.sha256(data).hexdigest()[:16],
                             "dxil_bytes": len(data),
                             **measure(rga, target, compute[0], rs_bin, folder, offline, invoke)})
    return [{field: row.get(field) for field in FIELDS} for row in rows]


def run_process(command):
    """A command's stdout and stderr together."""
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return done.stdout.decode("utf-8", errors="replace")


def compile_root_signature(dxc, work, which="generic"):
    """The `which` root signature file (a key of RS_FILES) compiled by `dxc` into `work`/rs.bin."""
    rs_bin = work / "rs.bin"
    source = RS_FILES[which]
    command = [str(dxc), "-T", "rootsig_1_1", "-E", RS_MACRO, "-Fo", str(rs_bin), str(source)]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if done.returncode != 0 or not rs_bin.is_file():
        raise ValueError(f"dxc could not compile {source.name}: " + done.stdout.decode("utf-8", errors="replace").strip())
    return rs_bin


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Comparison and Markdown.

def same_setup(a, b):
    """What differs between the setups of two result files: each a line naming the setting."""
    differences = []
    for key, what in (("rga_version", "RGA version"), ("offline", "compiler (--offline)"),
                      ("rs_sha256", "root signature"), ("targets", "targets")):
        values = [setup["setup"].get(key) for setup in (a, b)]
        if values[0] != values[1]:
            shown = [", ".join(v) if isinstance(v, list) else str(v) for v in values]
            differences.append(f"{what}: {shown[0]} vs {shown[1]}")
    return differences


def pair_rows(a_rows, b_rows):
    """(hash, target, row in A or None, row in B or None), in A's order, then B's own rows."""
    keyed_b = {(r["hash"], r["target"]): r for r in b_rows}
    keys = list(dict.fromkeys([(r["hash"], r["target"]) for r in a_rows] + list(keyed_b)))
    keyed_a = {(r["hash"], r["target"]): r for r in a_rows}
    return [(h, t, keyed_a.get((h, t)), keyed_b.get((h, t))) for h, t in keys]


def signed(n):
    return f"+{n:,}" if n > 0 else f"{n:,}"


def change(a, b):
    """"a → b (delta)" for two numbers."""
    return f"{a:,} → {b:,} ({signed(b - a)})"


def same_or_change(a, b):
    return f"{a}" if a == b else f"{a} → {b}"


def setup_line(setup):
    compiler = "RGA's bundled compiler (`--offline`)" if setup["offline"] else "RGA's default compiler (no `--offline`)"
    return (f"RGA {setup['rga_version']}, {compiler}, targets {', '.join(setup['targets'])}, "
            f"root signature sha256 `{setup['rs_sha256'][:16]}` ({setup['rs_source']})")


def markdown(a, b, name_a, name_b):
    """The comparison of result files `a` and `b` as Markdown for a GitHub comment."""
    lines = [f"### RGA register use: {name_a} → {name_b}", ""]
    differences = same_setup(a, b)
    if differences:
        lines += ["**The two runs differ in setup, so the deltas mix that with the translation:** "
                  + "; ".join(differences) + ".", ""]
    lines += ["| program | target | wave | VGPRs | SGPRs | scratch bytes | spills V/S | ISA bytes |",
              "|---|---|---|---|---|---|---|---|"]
    notes = []
    pairs = pair_rows(a["rows"], b["rows"])
    for program, target, ra, rb in pairs:
        if not (ra and rb and ra["status"] == "ok" and rb["status"] == "ok"):
            state = [f"{name} {r['status'] if r else 'not run'}" for name, r in ((name_a, ra), (name_b, rb))]
            notes.append(f"- `{program}` on {target}: {', '.join(state)}")
            continue
        spills = same_or_change(f"{ra['vgpr_spills']}/{ra['sgpr_spills']}", f"{rb['vgpr_spills']}/{rb['sgpr_spills']}")
        lines.append(f"| `{program}` | {target} | {same_or_change(ra['wave_size'], rb['wave_size'])} | "
                     f"{change(ra['vgprs'], rb['vgprs'])} | {change(ra['sgprs'], rb['sgprs'])} | "
                     f"{change(ra['scratch_bytes'], rb['scratch_bytes'])} | {spills} | "
                     f"{change(ra['isa_bytes'], rb['isa_bytes'])} |")
    if notes:
        lines += ["", "Not compared (the result files hold RGA's messages):", *notes]
    lines += ["", "DXIL (sha256, first 16 hex digits / bytes):", "",
              f"| program | {name_a} | {name_b} |", "|---|---|---|"]
    seen = set()
    for program, _, ra, rb in pairs:
        if program in seen:
            continue
        seen.add(program)
        cells = [f"`{r['dxil_sha256']}` / {r['dxil_bytes']:,}" if r and r["dxil_sha256"] else "–" for r in (ra, rb)]
        lines.append(f"| `{program}` | {cells[0]} | {cells[1]} |")
    lines += ["", f"Setup, {name_a}: {setup_line(a['setup'])}.",
              f"Setup, {name_b}: {setup_line(b['setup'])}." if differences else "Same setup for both.",
              "Command: `" + " ".join(rga_command("rga.exe", "<target>", "<program>.dxil", "rs.bin", "<program>.elf",
                                                  "<program>.csv", a["setup"]["offline"])) + "`",
              "Figures from RGA's analysis CSV; wave size from the ELF's PAL metadata."]
    return "\n".join(lines) + "\n"


# Command line.

def run_main(args, parser):
    hashes = list(args.hashes or [])
    try:
        if args.hash_file:
            hashes += read_hashes(args.hash_file.read_text(encoding="utf-8-sig"))
        hashes = read_hashes("\n".join(hashes))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not hashes:
        parser.error("give program hashes with --hashes or --hash-file")
    targets = list(dict.fromkeys(args.target or ["gfx1200"]))
    json_path, csv_path = (args.output.parent / (args.output.name + suffix) for suffix in (".json", ".csv"))
    if json_path.exists() or csv_path.exists():
        parser.error("choose a new output name")
    if not json_path.parent.is_dir():
        parser.error(f"no folder {json_path.parent} for the output")
    if not args.dxil_dir.is_dir():
        parser.error(f"no folder {args.dxil_dir}")
    if args.work.exists() and (not args.work.is_dir() or any(args.work.iterdir())):
        parser.error(f"the work folder {args.work} must be new or empty, so no earlier RGA output is read")
    rga_flags = ["--offline"] if args.offline else []
    try:
        version = parse_version(run_process([str(args.rga), "--version"]))
        supported = parse_targets(run_process([str(args.rga), "-s", "dx12", "-l", *rga_flags]))
    except OSError as exc:
        parser.error(f"cannot run RGA at {args.rga}: {exc}")
    except ValueError as exc:
        parser.error(str(exc))
    unsupported = [t for t in targets if t not in supported]
    if unsupported:
        parser.error(f"this RGA build has no dx12 target {', '.join(unsupported)}; it lists "
                     f"{', '.join(supported) or 'none'}")
    args.work.mkdir(parents=True, exist_ok=True)
    try:
        rs_bin = args.rs_bin or compile_root_signature(args.dxc, args.work, args.rs)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not rs_bin.is_file():
        parser.error(f"no root signature file {rs_bin}")
    names = [entry.name for entry in os.scandir(args.dxil_dir) if entry.is_file()]
    programs = {h: [(stage, args.dxil_dir / name) for stage, name in files]
                for h, files in index_programs(names, hashes).items()}
    rows = bench(programs, targets, args.rga, rs_bin, args.work, args.offline, run_process)
    result = {
        "setup": {
            "rga": str(args.rga),
            "rga_version": version,
            "offline": args.offline,
            "targets": targets,
            "rs_source": f"{args.rs_bin.name} as given" if args.rs_bin else RS_FILES[args.rs].name,
            "rs_sha256": sha256(rs_bin),
            "dxil_dir": str(args.dxil_dir),
        },
        "rows": rows,
    }
    with json_path.open("x", encoding="utf-8") as dest:
        dest.write(json.dumps(result, indent=2) + "\n")
    with csv_path.open("x", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({**r, "command": subprocess.list2cmdline(r["command"]) if r["command"] else ""}
                         for r in rows)
    for r in rows:
        if r["status"] == "ok":
            print(f"{r['hash']} {r['target']}: wave {r['wave_size']}, {r['vgprs']} VGPRs, {r['sgprs']} SGPRs, "
                  f"{r['scratch_bytes']} scratch bytes")
        else:
            print(f"{r['hash']} {r['target']}: {r['status']}: {r['error']}")
    return 0 if all(r["status"] in ("ok", "skipped") for r in rows) else 1


def compare_main(args, parser):
    try:
        a, b = (json.loads(path.read_text(encoding="utf-8")) for path in (args.a, args.b))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    names = args.names or [args.a.stem, args.b.stem]
    text = markdown(a, b, *names)
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as dest:
                dest.write(text)
        except OSError as exc:
            parser.error(f"cannot write a new {args.output}: {exc}")
    else:
        # The table has arrows a Windows console's code page lacks; GitHub reads UTF-8.
        sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure programs with RGA into <output>.json and <output>.csv")
    run.add_argument("output", type=Path, help="new output stem")
    run.add_argument("--rga", type=Path, required=True, help="rga.exe")
    run.add_argument("--dxil-dir", type=Path, required=True,
                     help="folder of translated programs (LARP_SHADER_SAVE or LARP_EMIT_DUMP)")
    run.add_argument("--hashes", nargs="+", metavar="HASH", help="program hashes")
    run.add_argument("--hash-file", type=Path, help="file of program hashes, # starts a comment")
    run.add_argument("--target", action="append", help="RGA target, repeatable (default gfx1200)")
    rs = run.add_mutually_exclusive_group(required=True)
    rs.add_argument("--rs-bin", type=Path, help="serialized root signature to use")
    rs.add_argument("--dxc", type=Path, help="dxc.exe, to compile rs.hlsl or rs-ext.hlsl")
    run.add_argument("--rs", choices=list(RS_FILES), default="generic",
                     help="root signature --dxc compiles: generic (rs.hlsl, default) or extended (rs-ext.hlsl)")
    run.add_argument("--offline", action="store_true", help="RGA's bundled compiler, not the installed driver's")
    run.add_argument("--work", type=Path, required=True, help="new or empty folder for RGA's own outputs")
    compare = commands.add_parser("compare", help="Markdown table of two result files")
    compare.add_argument("a", type=Path, help="result JSON of build A")
    compare.add_argument("b", type=Path, help="result JSON of build B")
    compare.add_argument("--names", nargs=2, metavar=("A", "B"), help="column names (default: file stems)")
    compare.add_argument("--output", type=Path, help="write the Markdown to this new UTF-8 file, not stdout")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_main(args, run)
    return compare_main(args, compare)


if __name__ == "__main__":
    sys.exit(main())
