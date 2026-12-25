# Additional prospective transfer check on physical systems

This supplements [the registered simulation experiment](PHASE_C_FIT_ALLOCATION_PLAN.md).
Use a separate panel of seven previously unused, single-output
experimental time series from the [DaISy catalog](https://homes.esat.kuleuven.be/~smc/daisy/daisydata.html).
Select by published data layout alone. File shapes, checksums and the
first four fitting rows of the heating record were checked to identify
the time column. No forecast or held-out error was used in this choice.
This is a forecasting exercise conditional on recorded inputs. An input
can itself be measured or affected by control. No causal effect is assumed.

| Record and documentation | DaISy code | Input(s) | Forecast | Interval | Rows |
|---|---|---|---|---|---:|
| [Heat exchanger](https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/exchanger.txt) | 97-002 | Liquid flow | Outlet temperature | 1 s | 4000 |
| [Ball and beam](https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/ballbeam.txt) | 96-004 | Beam angle | Ball position | 0.1 s | 1000 |
| [Laboratory dryer](https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/dryer.txt) | 96-006 | Heater voltage | Air temperature | 1 tick | 1000 |
| [Wing flutter](https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/flutter.txt) | 96-008 | Recorded input | Recorded output | 1 tick | 1024 |
| [Flexible arm](https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/robot_arm.txt) | 96-009 | Reaction torque | Acceleration | 1 tick | 1024 |
| [Layered wall](https://ftp.esat.kuleuven.be/pub/SISTA/data/thermic/thermic_res_wall.txt) | 96-011 | Interior and exterior temperatures | Heat flow density | 1 tick | 1680 |
| [Lamp and plate](https://ftp.esat.kuleuven.be/pub/SISTA/data/thermic/heating_system.txt) | 99-001 | Lamp voltage | Plate temperature | 2 s | 801 |

Use the inputs in their original units. Remove the timestamp from the
exchanger and lamp records. Where the data sheet omits the sample interval,
work in sample ticks. Supply only channel descriptions and the same
estimation summaries to Qwen. Use both seeds and the same observation,
inference, search, fitting and scoring protocol as in the main plan.
The cutoff is $\lfloor 3n/4 \rfloor$ chronological rows in each series.
The earlier three quarters of that prefix are used for estimation.
The remainder of the prefix is the internal selection set. After refitting
gains on the prefix, forecast the last quarter using the supplied input
history with no updates from the observed target. Each device contributes
one continuation and one paired result averaged over both seeds. Report
all seven separately. The sample is small and selected for compatibility.
Keep the primary simulation contrast and the earlier six devices separate.
These seven records never train the allocation rule.

Source acknowledgement follows De Moor B.L.R. (ed.), *DaISy, Database
for the Identification of Systems*, Department of Electrical Engineering,
ESAT/STADIUS, KU Leuven, Belgium, accessed December 24, 2026 HST. The
linked records are in the process industry, mechanical and thermic
sections. Do not redistribute the data in the repository.
