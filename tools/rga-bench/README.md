# Register use of translated programs on AMD targets

`rga_bench.py` compiles translated compute programs offline with AMD's Radeon
GPU Analyzer (RGA) and reports, per program and target, the VGPRs, SGPRs,
scratch bytes, VGPR/SGPR spills, LDS bytes, ISA size and wave size the AMD
compiler gives them. `compare` turns the results of two translator builds into
a Markdown table of deltas for a GitHub comment. No game run and no AMD card
are needed for the measurement itself.

Run with Python 3.9 or newer on Windows (RGA's DirectX 12 mode is
Windows-only). It needs `rga.exe`, and `dxc.exe` from the Windows SDK unless a
serialized root signature is given with `--rs-bin`.

## Translated programs from two builds

Programs are named by the 16-hex-digit hash larp's log gives them (`hash=`):
the start of the blake3 hash of the console's shader container. Save the
translations of each build into a folder of its own, by one of two routes, and
use the same route and the same translator environment (`LARP_*` switches) for
both builds:

- **In game:** run with `LARP_SHADER_SAVE=<folder>`. Each program the layer
  translates is written as `<hash>.<stage>.dxil`, beside the console's original
  `<hash>.<stage>.cdxil`, which the bench ignores. The file is the translator's
  output, before any shader replacement. Only programs the title asked for in
  that session are saved, so play the same scene with both builds.
- **Offline:** run `larp translate --list <path>` with
  `LARP_EMIT_DUMP=<folder>` (an existing folder). Each emitted program is
  written under its label, ending `_<hash>__<code8>_<Stage>.dxil`. This file is
  taken after shader replacement, so a replaced program is the replacement's
  code, and before `--validate` signs it. A container whose code equals one
  already translated is listed as a duplicate and not written again, so some
  hashes may be missing.

The bench finds both name shapes in `--dxil-dir`. It measures `compute`
programs only: RGA compiles the other stages only as part of a whole graphics
pipeline (`--gpso` and its other stages), so they are reported as skipped.

## Measure and compare

```powershell
$rga = 'C:\tools\rga-2.15\rga.exe'
$dxc = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe'
python rga_bench.py run main --rga $rga --dxc $dxc --dxil-dir D:\saved\main `
    --hash-file hashes.txt --target gfx1200 --target gfx1201 --work D:\rga\main
python rga_bench.py run branch --rga $rga --dxc $dxc --dxil-dir D:\saved\branch `
    --hash-file hashes.txt --target gfx1200 --target gfx1201 --work D:\rga\branch
python rga_bench.py compare main.json branch.json --output comparison.md
python -m unittest
```

Hashes come from `--hashes` or a `--hash-file` (spaces, commas or lines; `#`
starts a comment). `--target` is repeatable and defaults to `gfx1200`. For
each program and target, `run` calls

    rga.exe -s dx12 -c <target> --cs-blob <program>.dxil --rs-bin rs.bin -b <program>.elf -a <program>.csv

once, so a failing target never hides another's result. It writes
`<output>.json` (the setup and one row per program and target) and
`<output>.csv` (the rows), both new files. Each row has the program's DXIL
sha256 (first 16 hex digits) and size, the figures, and the exact command.
A row's status is `ok`, `failed` (with RGA's own error line; RGA exits 0 when
it fails, so the bench checks for its output files), `skipped` (not a compute
program) or `missing` (no file with that hash). The exit status is 1 when a
row failed or is missing.

The `--work` folder must be new or empty, so no output of an earlier run is
read. It keeps RGA's own outputs per program: the ELF, the analysis CSV and
the console output of each target. The ELF and the DXIL are compiled from the
title's shaders: don't attach them to issues or commit them.

`compare` prints the deltas (B minus A), the DXIL hashes of both builds, the
setup and a command template without local paths. When the two result files
differ in RGA version, compiler, root signature or targets, it says so above
the table. Rows that failed, were skipped or exist in one file only are listed
below it. `--names A B` sets the column names (default: the file names).
`--output` writes the Markdown to a new UTF-8 file; without it, it goes to
stdout as UTF-8, which a console redirect may re-encode.

## What the figures are

VGPRs, SGPRs, scratch, spills, LDS and ISA size come from RGA's analysis CSV
(`USED_VGPRs`, `USED_SGPRs`, `SCRATCH_MEM`, `VGPR_SPILLS`, `SGPR_SPILLS`,
`USED_LDS_BYTES`, `ISA_SIZE`). RGA 2.15 writes 0 in the CSV's
`WAVEFRONT_SIZE` column for these programs, so the wave size is read from the
ELF's PAL metadata instead (the compute hardware stage's `.wavefront_size`). The bench also checks that the
metadata's VGPR, SGPR and scratch figures equal the CSV's, and fails the row
when they don't.

- **Generic root signature.** `rs.hlsl` declares a generic root signature
  (`--dxc` compiles it into the work folder): a CBV at b0, an SRV table at
  t128 space1, root SRVs at t252 and t253 space1 and a sampler table, 8 of the
  64 DWORDs a root signature may have. It is not the root signature larp
  builds for a program at run time, so the figures compare two translations
  with each other; they are not the counts the driver reaches in game. Keep
  the same root signature for both builds; the results record its sha256.
- **Extended root signature.** A program that binds a root descriptor
  `rs.hlsl` lacks fails in RGA with "compute pipeline state creation failed".
  Of 30 of the costliest compute programs, 5 did: they bind root SRVs at
  t248 to t250 and t255 and root UAVs at u248, u249, u252 and u254, all in
  space1. `--rs extended` makes `--dxc` compile `rs-ext.hlsl` instead:
  `rs.hlsl` plus those eight root descriptors, 24 of the 64 DWORDs (a root
  CBV, SRV or UAV costs 2, a table 1). It is as generic as `rs.hlsl`. The
  default stays `rs.hlsl`, because the driver may place root arguments past
  its user-data registers differently with 16 more DWORDs, which could move a
  program's SGPR count; the bench has not measured that. Use one choice for
  both builds, and for all programs of a comparison; `compare` reports a
  difference in root signature above its table. `--rs` has no effect with
  `--rs-bin`.
- **Compiler.** Without `--offline`, RGA may compile with the installed AMD
  driver; note the driver version with the results. With `--offline` it uses
  the compiler bundled with RGA. Keep the same choice for both builds.
- **Targets.** The targets depend on the RGA build: `rga.exe -s dx12 -l`
  lists them, and the bench refuses a target that list lacks. RGA 2.15.0.30's
  DirectX 12 mode lists no RDNA 2 (`gfx103x`) target.
- **Registers are not frame time.** Fewer registers or less scratch does not
  by itself make a frame faster: a heavy program may not be register-bound.
  Pair a comparison with an in-game A/B of the same builds on the same card
  with `LARP_CARD_TIMES=1` (see `tools/frame-report` and
  `tools/queue-report`), and report both.
- The result files keep local paths (RGA, the DXIL folder, each command);
  share the `compare` output rather than the files.
