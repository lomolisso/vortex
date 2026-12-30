# Layout of one block, ASAP7

One command takes a block from the RTL to timing after layout (Genus, Innovus, Quantus, Tempus):

    mkdir build && cd build
    SRAM_KIT=<folder> <repository>/hw/syn/layout/run.sh l2bank 1000 <result folder>

The arguments are the block (`blocks.tsv`), the clock in ps and the result folder, a new one for every run. Eight cores (`THREADS`) and 24 GB are enough for `l2bank`.
The machine needs Genus, Innovus, Quantus and Tempus, the ASAP7 kit under `~/pdks` with its `setup_env.sh`, and the Vortex tools (Verilator, sv2v; `TOOLDIR`, default `/opt`). Variables:

- `SRAM_KIT`: folder with the abstracts (LEF, 4x scale) of the drawn memories that `asap7/drawn.json` names. A block that uses one stops without it.
- `TOOL_IMAGE`: command that enters the image with the Vortex tools, put before each command that needs them; it must keep the current folder and all paths. Empty: they run directly.
- `SAIF`: activity of the block in a test, read after synthesis; `rpt/activity.rpt` gives the share of annotated pins. The file comes from `ci/blackbox.sh --saif=<instance>@<start>:<stop>`, cut with `hw/scripts/saif_filter.py --instance <instance, with slashes> --top <top module> --rename-root`; the test must run with the shape of `blocks.tsv`. Empty: no such step.
- `SOURCE_ID`: name of the sources in the result line. Empty: the commit, from git.

The last line of the output, also `line.txt` in the result folder, holds the clock, areas, wire length, violations, macro check and mark.
The rest of the folder: `rpt/`, one log per stage, netlist, layout and extracted wires. `FROM=<result folder>` before `run.sh` starts at the layout with that netlist.

- Setup is optimised at ss (0.63 V, 100 C); 1,000 ps is the usual clock. `CORNER=tt` before `run.sh` optimises at tt (0.7 V, 25 C) instead; the ss clock of such a run says little about what the block can reach (one L2 bank: 1,445 ps, against 1,037 ps when optimised at ss). The result line names the corner of the optimisation. The clock is reported at both, always with typical wires, the only deck of the kit.
- Hold is repaired and reported at tt, ss and ff (0.77 V, 0 C). A run with a hold failure is not clean. At ff the memories are not qualified: their hold times and early outputs are assumed.
- A clock counts only register to register; the ports have placeholder constraints.
- Memories: `asap7/drawn.json` lists the drawn macros and their simulated times; every other shape is a model scaled to them. `rams.tsv` splits the memories that exist only in a reduced shape; all others are in `hw/syn/sram/macros.tsv`. A result with macros is marked assumed until its macros are qualified.
- Paths from or to a memory that is not a qualified drawn macro are provisional: the line gives them apart from all others, and the worst path again with 100 ps (`LATE`) more access time on those memories. The cycle limit of the macro itself stays as it was. `STAGES="sta late" FROM=<result folder>` repeats only the timing.
- The run stops when a module or a macro is missing, or when names, counts or bits of the macros differ between RTL, netlist and layout.
