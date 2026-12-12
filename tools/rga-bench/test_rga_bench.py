import contextlib
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import rga_bench

# RGA 2.15's analysis CSV header for a compute program. The AVAILABLE_* columns are decoys: they differ from the
# USED_* figures, so a parser reading by position or by a loose name match picks the wrong number.
HEADER = ("DEVICE,SCRATCH_MEM,THREADS_PER_WORKGROUP,WAVEFRONT_SIZE,AVAILABLE_LDS_BYTES,USED_LDS_BYTES,"
          "AVAILABLE_SGPRs,USED_SGPRs,SGPR_SPILLS,AVAILABLE_VGPRs,USED_VGPRs,VGPR_SPILLS,"
          "CL_WORKGROUP_X_DIMENSION,CL_WORKGROUP_Y_DIMENSION,CL_WORKGROUP_Z_DIMENSION,ISA_SIZE")


def analysis(device, scratch, lds, sgprs, sgpr_spills, vgprs, vgpr_spills, isa):
    return f"{device},{scratch},0,0,65536,{lds},106,{sgprs},{sgpr_spills},256,{vgprs},{vgpr_spills},0,0,0,{isa}"


# MessagePack, encoded by hand from the format's spec.
def text(s):
    return bytes([0xA0 | len(s)]) + s.encode()


def uint(n):
    return bytes([n]) if n < 0x80 else b"\xcc" + bytes([n]) if n < 0x100 else b"\xcd" + struct.pack(">H", n)


def stage(wave, vgprs, sgprs, scratch, vgpr_max):
    entries = [(".wavefront_size", wave), (".vgpr_count", vgprs), (".vgpr_count_max", vgpr_max),
               (".sgpr_count", sgprs), (".scratch_memory_size", scratch)]
    return bytes([0x80 | len(entries)]) + b"".join(text(k) + uint(v) for k, v in entries)


def metadata(cs):
    # {"amdpal.version": [3, 0], "amdpal.pipelines": [{".hardware_stages": {".ps": decoy, ".cs": cs}}]}
    return (b"\x82" + text("amdpal.version") + b"\x92\x03\x00" + text("amdpal.pipelines") + b"\x91\x81"
            + text(".hardware_stages") + b"\x82" + text(".ps") + stage(64, 7, 9, 0, 7) + text(".cs") + cs)


def padded(data):
    return data + b"\0" * (-len(data) % 4)


def note(name, kind, desc):
    return struct.pack("<III", len(name) + 1, len(desc), kind) + padded(name + b"\0") + padded(desc)


def elf(notes):
    """A little-endian ELF64 file: a null section, a decoy PROGBITS section, then a SHT_NOTE section."""
    body = b"\x00" * 8 + notes
    shoff = 64 + len(body) + (-len(body) % 8)
    header = (b"\x7fELF\x02\x01\x01" + b"\0" * 9
              + struct.pack("<HHIQQQIHHHHHH", 1, 224, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0))

    def section(kind, offset, size):
        return struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, offset, size, 0, 0, 1, 0)

    sections = section(0, 0, 0) + section(1, 64, 8) + section(7, 72, len(notes))
    return header + body + b"\0" * (shoff - 64 - len(body)) + sections


def code_object(wave=32, vgprs=256, sgprs=102, scratch=2464):
    cs = stage(wave, vgprs, sgprs, scratch, 512)
    return elf(note(b"AMD", 1, b"\x01\x02\x03\x04") + note(b"AMDGPU", 32, metadata(cs)))


class HashListTests(unittest.TestCase):
    def test_separators_comments_case_and_repeats(self):
        listed = ("39F0E9AEB156A61C, a53a7977fe762268  # main loop\n\n# 6697dff15287e544\n"
                  "776d835da5ffa646 39f0e9aeb156a61c")
        self.assertEqual(rga_bench.read_hashes(listed),
                         ["39f0e9aeb156a61c", "a53a7977fe762268", "776d835da5ffa646"])

    def test_a_word_that_is_not_a_hash_names_its_line(self):
        with self.assertRaises(ValueError) as caught:
            rga_bench.read_hashes("39f0e9aeb156a61c\n39f0e9aeb156a61c.compute.dxil")
        self.assertIn("line 2", str(caught.exception))


class ProgramIndexTests(unittest.TestCase):
    def test_saved_and_dumped_names(self):
        names = [
            "39f0e9aeb156a61c.compute.dxil",
            "39f0e9aeb156a61c.compute.cdxil",  # the console's original
            "a53a7977fe762268.pixel.dxil",
            "1111111111111111.compute.dxil",  # not asked for
            "C__game_shaders_bin_0x1f00_name__776d835da5ffa646__0a1b2c3d_Cs.dxil",
            "C__game_shaders_bin_0x2000_name__2222222222222222__0a1b2c3d_Cs.dxil",  # not asked for
        ]
        found = rga_bench.index_programs(names, ["39f0e9aeb156a61c", "a53a7977fe762268", "776d835da5ffa646",
                                                 "5cf00dc39042edaf"])
        self.assertEqual(found["39f0e9aeb156a61c"], [("compute", "39f0e9aeb156a61c.compute.dxil")])
        self.assertEqual(found["a53a7977fe762268"], [("pixel", "a53a7977fe762268.pixel.dxil")])
        self.assertEqual(found["776d835da5ffa646"],
                         [("compute", "C__game_shaders_bin_0x1f00_name__776d835da5ffa646__0a1b2c3d_Cs.dxil")])
        self.assertEqual(found["5cf00dc39042edaf"], [])
        self.assertNotIn("1111111111111111", found)


class RgaOutputTests(unittest.TestCase):
    def test_analysis_reads_used_figures_of_the_target_row(self):
        csv_text = "\n".join([HEADER, analysis("gfx1201", 16, 128, 99, 1, 200, 2, 4000),
                              analysis("gfx1200", 2464, 512, 102, 0, 254, 3, 451172)])
        self.assertEqual(rga_bench.parse_analysis(csv_text, "gfx1200"), {
            "vgprs": 254, "sgprs": 102, "scratch_bytes": 2464, "vgpr_spills": 3, "sgpr_spills": 0,
            "lds_bytes": 512, "isa_bytes": 451172})

    def test_analysis_without_the_target_or_a_column(self):
        with self.assertRaises(ValueError) as caught:
            rga_bench.parse_analysis("\n".join([HEADER, analysis("gfx1201", 0, 0, 1, 0, 1, 0, 1)]), "gfx1200")
        self.assertIn("found 0", str(caught.exception))
        without_isa = HEADER.rsplit(",", 1)[0] + "\n" + analysis("gfx1200", 0, 0, 1, 0, 1, 0, 1).rsplit(",", 1)[0]
        with self.assertRaises(ValueError) as caught:
            rga_bench.parse_analysis(without_isa, "gfx1200")
        self.assertIn("ISA_SIZE", str(caught.exception))

    def test_version_and_target_list(self):
        self.assertEqual(rga_bench.parse_version("\nRadeon GPU Analyzer Version: 2.15.0.30 (10/02/2026)\n"),
                         "2.15.0.30")
        listing = ("gfx1100 (RDNA3)\n\tAMD Radeon RX 7900 XTX\ngfx1151 (RDNA3.5)\n\tAMD Radeon(TM) 8060S\n"
                   "gfx1200 (RDNA4)\n")
        self.assertEqual(rga_bench.parse_targets(listing), ["gfx1100", "gfx1151", "gfx1200"])
        with self.assertRaises(ValueError):
            rga_bench.parse_version("usage: rga.exe [options]")

    def test_error_lines_come_from_rga_output(self):
        output = ("Building for gfx1031...\nError: no supported target detected for 'gfx1031', \n"
                  "For the list of supported targets run: rga -s dx12 -l\nfailed.\n")
        self.assertEqual(rga_bench.rga_error(output), "Error: no supported target detected for 'gfx1031',")
        self.assertEqual(rga_bench.rga_error("Building...\nfailed.\n"), "failed.")

    def test_command_and_output_names(self):
        work = Path("out")
        command = rga_bench.rga_command("rga.exe", "gfx1200", "X.dxil", "rs.bin", work / "X.elf", work / "X.csv", False)
        self.assertEqual(command, ["rga.exe", "-s", "dx12", "-c", "gfx1200", "--cs-blob", "X.dxil", "--rs-bin",
                                   "rs.bin", "-b", str(work / "X.elf"), "-a", str(work / "X.csv")])
        self.assertEqual(rga_bench.rga_command("r", "t", "d", "s", "e", "a", True)[-1], "--offline")
        self.assertEqual(rga_bench.rga_outputs(work / "X.elf", work / "X.csv", "gfx1200"),
                         (work / "gfx1200_X.elf", work / "gfx1200_X_comp.csv"))


class MetadataTests(unittest.TestCase):
    def test_messagepack_values(self):
        self.assertEqual(rga_bench.unpack(b"\xcd\x01\x00")[0], 256)
        self.assertEqual(rga_bench.unpack(b"\xff")[0], -1)
        self.assertEqual(rga_bench.unpack(b"\xd9\x03abc")[0], "abc")
        self.assertEqual(rga_bench.unpack(b"\x92\xc3\xc0")[0], [True, None])
        self.assertEqual(rga_bench.unpack(b"\xde\x00\x01\xa1k\xce\x00\x01\x00\x00")[0], {"k": 65536})
        with self.assertRaises(ValueError) as caught:
            rga_bench.unpack(b"\x92\x01")
        self.assertIn("ends inside", str(caught.exception))

    def test_wave_size_of_the_compute_stage(self):
        figures = {"vgprs": 256, "sgprs": 102, "scratch_bytes": 2464}
        self.assertEqual(rga_bench.wave_and_check(code_object(wave=32), figures), 32)
        self.assertEqual(rga_bench.wave_and_check(code_object(wave=64), figures), 64)

    def test_metadata_that_disagrees_with_the_analysis(self):
        with self.assertRaises(ValueError) as caught:
            rga_bench.wave_and_check(code_object(sgprs=103), {"vgprs": 256, "sgprs": 102, "scratch_bytes": 2464})
        self.assertIn("sgprs 102", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            rga_bench.wave_and_check(code_object(wave=0), {"vgprs": 256, "sgprs": 102, "scratch_bytes": 2464})
        self.assertIn("wavefront size 0", str(caught.exception))

    def test_files_without_metadata(self):
        with self.assertRaises(ValueError) as caught:
            rga_bench.amdgpu_metadata(elf(note(b"AMD", 1, b"\x01\x02\x03\x04")))
        self.assertIn("no AMDGPU metadata", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            rga_bench.amdgpu_metadata(b"MZ" + b"\0" * 100)
        self.assertIn("not a little-endian ELF64", str(caught.exception))


class RootSignatureTests(unittest.TestCase):
    @staticmethod
    def parameters(which):
        """The root signature's entries as text, and its size in DWORDs."""
        source = rga_bench.RS_FILES[which].read_text(encoding="utf-8")
        macro = re.search(r'#define RS "(.*)"', source).group(1)
        entries = re.findall(r"(?:CBV|SRV|UAV|DescriptorTable)\((?:[^()]|\([^()]*\))*\)", macro)
        cost = {"CBV": 2, "SRV": 2, "UAV": 2, "DescriptorTable": 1}
        return entries, sum(cost[e.split("(")[0]] for e in entries)

    def test_extended_is_the_generic_plus_root_descriptors_within_64_dwords(self):
        generic, generic_dwords = self.parameters("generic")
        extended, extended_dwords = self.parameters("extended")
        self.assertEqual(extended[:len(generic)], generic)
        self.assertTrue(all(e.startswith(("SRV(", "UAV(")) and "space=1" in e for e in extended[len(generic):]))
        self.assertEqual((generic_dwords, extended_dwords), (8, 24))
        self.assertLessEqual(extended_dwords, 64)

    def test_dxc_gets_the_file_that_was_asked_for(self):
        done = subprocess.CompletedProcess([], 0, stdout=b"")
        for which, name in (("generic", "rs.hlsl"), ("extended", "rs-ext.hlsl")):
            with tempfile.TemporaryDirectory() as temp, mock.patch.object(subprocess, "run", return_value=done) as run:
                (Path(temp) / "rs.bin").write_bytes(b"x")
                rga_bench.compile_root_signature("dxc.exe", Path(temp), which)
            command = run.call_args.args[0]
            self.assertEqual(Path(command[-1]).name, name)
            self.assertEqual(command[1:5], ["-T", "rootsig_1_1", "-E", "RS"])

    def test_run_option_defaults_to_the_generic_signature(self):
        seen = []
        with mock.patch.object(rga_bench, "run_main", side_effect=lambda args, parser: seen.append(args) or 0):
            base = ["run", "out", "--rga", "r", "--dxil-dir", "d", "--dxc", "x", "--work", "w"]
            rga_bench.main(base)
            rga_bench.main(base + ["--rs", "extended"])
        self.assertEqual([a.rs for a in seen], ["generic", "extended"])


class BenchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "work"
        self.work.mkdir()

    def program(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def fake_rga(self, results):
        """An RGA stand-in: for a target in `results` it writes what RGA writes, else only an error."""
        def invoke(command):
            target = command[command.index("-c") + 1]
            elf_arg, analysis_arg = Path(command[command.index("-b") + 1]), Path(command[command.index("-a") + 1])
            if target not in results:
                return f"Building for {target}...\nError: no supported target detected for '{target}', \nfailed.\n"
            elf, csv_file = rga_bench.rga_outputs(elf_arg, analysis_arg, target)
            figures, wave = results[target]
            vgprs, sgprs, scratch = figures
            csv_file.write_text(HEADER + "\n" + analysis(target, scratch, 0, sgprs, 0, vgprs, 0, 9000) + "\n")
            elf.write_bytes(code_object(wave, *figures))
            return f"Building for {target}...\nsucceeded.\n"
        return invoke

    def test_rows_per_program_and_target(self):
        compute = self.program("39f0e9aeb156a61c.compute.dxil", b"abc")
        pixel = self.program("a53a7977fe762268.pixel.dxil", b"xyz")
        programs = {"39f0e9aeb156a61c": [("compute", compute)], "a53a7977fe762268": [("pixel", pixel)],
                    "776d835da5ffa646": []}
        rows = rga_bench.bench(programs, ["gfx1200", "gfx1031"], "rga.exe", "rs.bin", self.work, False,
                               self.fake_rga({"gfx1200": ((245, 103, 0), 64)}))
        by_key = {(r["hash"], r["target"]): r for r in rows}
        self.assertEqual(len(rows), 6)
        ok = by_key["39f0e9aeb156a61c", "gfx1200"]
        self.assertEqual(
            (ok["status"], ok["vgprs"], ok["sgprs"], ok["scratch_bytes"], ok["wave_size"], ok["isa_bytes"]),
            ("ok", 245, 103, 0, 64, 9000))
        # sha256("abc"), from FIPS 180-2's example.
        self.assertEqual((ok["dxil_sha256"], ok["dxil_bytes"]), ("ba7816bf8f01cfea", 3))
        failed = by_key["39f0e9aeb156a61c", "gfx1031"]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("no supported target detected for 'gfx1031'", failed["error"])
        self.assertTrue((self.work / "39f0e9aeb156a61c" / "gfx1031_39f0e9aeb156a61c.log").is_file())
        self.assertEqual(by_key["a53a7977fe762268", "gfx1200"]["status"], "skipped")
        self.assertEqual(by_key["776d835da5ffa646", "gfx1200"]["status"], "missing")
        self.assertEqual(list(rows[0]), rga_bench.FIELDS)

    def test_run_refuses_a_work_folder_with_files(self):
        (self.work / "gfx1200_39f0e9aeb156a61c_comp.csv").write_text("old")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            rga_bench.main(["run", str(self.root / "result"), "--rga", "rga.exe", "--dxil-dir", str(self.root),
                            "--hashes", "39f0e9aeb156a61c", "--rs-bin", "rs.bin", "--work", str(self.work)])
        self.assertIn("must be new or empty", stderr.getvalue())


def result(rows, **setup):
    base = {"rga": "C:/private/rga.exe", "rga_version": "2.15.0.30", "offline": False, "targets": ["gfx1200"],
            "rs_source": "generic rs.hlsl", "rs_sha256": "d7d12793cfb731fb" + "0" * 48, "dxil_dir": "C:/private/dxil"}
    return {"setup": {**base, **setup}, "rows": rows}


def row(program, target, vgprs, sgprs, scratch, wave=32, sha="0123456789abcdef", size=127916, status="ok"):
    figures = {"vgprs": vgprs, "sgprs": sgprs, "scratch_bytes": scratch, "vgpr_spills": 0, "sgpr_spills": 0,
               "lds_bytes": 0, "isa_bytes": 1000}
    if status != "ok":
        figures = dict.fromkeys(figures)
    return {"hash": program, "stage": "compute", "target": target, "status": status,
            "wave_size": wave if status == "ok" else None, **figures, "dxil_sha256": sha, "dxil_bytes": size,
            "error": None if status == "ok" else "Error: C:/private/x", "command": ["C:/private/rga.exe"]}


class CompareTests(unittest.TestCase):
    def test_deltas_and_dxil_table(self):
        a = result([row("39f0e9aeb156a61c", "gfx1200", 256, 102, 2464, sha="059e84c4fde3d30b"),
                    row("776d835da5ffa646", "gfx1200", 144, 100, 0)])
        b = result([row("39f0e9aeb156a61c", "gfx1200", 240, 104, 0, sha="bc511395725ce2bc", size=123228),
                    row("776d835da5ffa646", "gfx1200", 144, 100, 0)])
        text = rga_bench.markdown(a, b, "main", "branch")
        self.assertIn("| `39f0e9aeb156a61c` | gfx1200 | 32 | 256 → 240 (-16) | 102 → 104 (+2) "
                      "| 2,464 → 0 (-2,464) |", text)
        self.assertIn("| `776d835da5ffa646` | gfx1200 | 32 | 144 → 144 (0) | 100 → 100 (0) | 0 → 0 (0) |", text)
        self.assertIn("| `39f0e9aeb156a61c` | `059e84c4fde3d30b` / 127,916 | `bc511395725ce2bc` / 123,228 |", text)
        self.assertIn("root signature sha256 `d7d12793cfb731fb`", text)
        self.assertIn("Same setup for both.", text)
        self.assertNotIn("differ in setup", text)
        self.assertNotIn("private", text)

    def test_setup_differences_and_rows_not_compared(self):
        a = result([row("39f0e9aeb156a61c", "gfx1200", 256, 102, 2464),
                    row("39f0e9aeb156a61c", "gfx1201", 256, 102, 2464)])
        b = result([row("39f0e9aeb156a61c", "gfx1200", 256, 102, 2464, wave=64),
                    row("39f0e9aeb156a61c", "gfx1201", 0, 0, 0, status="failed"),
                    row("a53a7977fe762268", "gfx1200", 245, 103, 0)],
                   rga_version="2.14.0.1", targets=["gfx1200", "gfx1201"])
        text = rga_bench.markdown(a, b, "A", "B")
        self.assertIn("RGA version: 2.15.0.30 vs 2.14.0.1", text)
        self.assertIn("targets: gfx1200 vs gfx1200, gfx1201", text)
        self.assertNotIn("root signature: ", text)
        self.assertIn("| `39f0e9aeb156a61c` | gfx1200 | 32 → 64 |", text)
        self.assertIn("- `39f0e9aeb156a61c` on gfx1201: A ok, B failed", text)
        self.assertIn("- `a53a7977fe762268` on gfx1200: A not run, B ok", text)
        self.assertNotIn("| `a53a7977fe762268` | gfx1200 |", text)
        self.assertNotIn("private", text)

    def test_compare_writes_utf8_under_a_console_code_page(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "main.json"
            path.write_text(json.dumps(result([row("39f0e9aeb156a61c", "gfx1200", 256, 102, 2464)])))
            done = subprocess.run([sys.executable, str(Path(rga_bench.__file__)), "compare", str(path), str(path)],
                                  capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"}, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("### RGA register use: main → main", done.stdout.decode("utf-8"))

    def test_compare_writes_a_new_utf8_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path, output = Path(temp) / "main.json", Path(temp) / "comparison.md"
            path.write_text(json.dumps(result([row("39f0e9aeb156a61c", "gfx1200", 256, 102, 2464)])))
            self.assertEqual(rga_bench.main(["compare", str(path), str(path), "--output", str(output)]), 0)
            self.assertIn("256 → 256 (0)", output.read_text(encoding="utf-8"))
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                rga_bench.main(["compare", str(path), str(path), "--output", str(output)])
            self.assertIn("cannot write a new", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
