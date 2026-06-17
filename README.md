# GeoParquet Flood Risk Toolkit

A set of three GUI-based Python tools for **large-scale geospatial flood-risk analysis**. The toolkit is built around the Apache Parquet columnar format, letting you process **datasets of tens of GB and hundreds of millions of rows** on an ordinary workstation. Together the tools cover the full workflow: **GIS format conversion → field calculation and data preparation → Expected Annual Damage (EAD) and composite risk-index computation.**

Every tool ships with a graphical interface (GUI), so no coding is required to use them. At the same time, the calculation engines are written in a modular way to make reuse and extension straightforward.

---

## Table of Contents

- [Tools at a Glance](#tools-at-a-glance)
- [Typical Workflow](#typical-workflow)
- [Installation](#installation)
- [Tool 1 — GeoParquet Converter (GDB ⇄ Parquet)](#tool-1--geoparquet-converter-gdb--parquet)
- [Tool 2 — Parquet Field Calculator](#tool-2--parquet-field-calculator)
- [Tool 3 — Flood EAD Calculator](#tool-3--flood-ead-calculator)
  - [The EAD Methodology](#the-ead-methodology)
  - [Worked Example (step-by-step hand calculation)](#worked-example-step-by-step-hand-calculation)
  - [Composite Risk Index Example](#composite-risk-index-example)
  - [Input / Output Data Format](#input--output-data-format)
- [Notes & Caveats](#notes--caveats)
- [References](#references)
- [License](#license)

---

## Tools at a Glance

| File | Name | Purpose | Core dependencies |
|---|---|---|---|
| `geoparquet_converter.py` | GeoParquet Converter | **Bidirectional conversion** between ESRI Geodatabase (`.gdb`) and Apache Parquet | GDAL/OGR, PyArrow |
| `parquet_field_calculator.py` | Parquet Field Calculator | **Field calculation, add/delete/rename/reorder** on Parquet files — like the ArcGIS Field Calculator, but for very large data | Polars, PyArrow |
| `flood_ead_calculator.py` | Flood EAD Calculator | Compute **Expected Annual Damage (EAD)** and a **composite flood risk index** from multi-return-period water depths | NumPy, Pandas, PyArrow |

The three tools are independent and can be run on their own, but by design they form a coherent processing pipeline.

---

## Typical Workflow

```
 ┌──────────────────────┐    ┌───────────────────────────┐    ┌──────────────────────────┐
 │  (1) GeoParquet       │    │  (2) Parquet Field         │    │  (3) Flood EAD           │
 │      Converter        │ →  │      Calculator            │ →  │      Calculator          │
 │                       │    │                            │    │                          │
 │  .gdb  →  .parquet    │    │  normalize depths /        │    │  EAD + composite risk    │
 │  (export GIS data to  │    │  build exposure &          │    │  index, written back     │
 │   columnar format)    │    │  vulnerability fields      │    │  to .parquet             │
 └──────────────────────┘    └───────────────────────────┘    └──────────────────────────┘
                                                                          │
                                                                          ▼
                                                              ┌──────────────────────────┐
                                                              │  (1) GeoParquet Converter │
                                                              │      .parquet  →  .gdb    │
                                                              │  (back to GIS for mapping)│
                                                              └──────────────────────────┘
```

1. **Convert** — Use *GeoParquet Converter* to export layers (e.g. obtained from raster zonal extraction in ArcGIS) from `.gdb` to `.parquet`, giving you highly compressed, stream-readable columnar data.
2. **Prepare** — Use *Parquet Field Calculator* to **normalize** the raw water-depth fields (scale to 0–1) and to construct derived fields such as Exposure and Vulnerability.
3. **Compute** — Use *Flood EAD Calculator* to map each (normalized) water-depth column to its return period and compute `Hazard_Index_EAD` and `Risk_Index`, writing a new `.parquet`.
4. **Convert back (optional)** — Use *GeoParquet Converter* again to turn the result `.parquet` back into a `.gdb` for cartography in GIS.

---

## Installation

### Requirements

- **Python ≥ 3.9**
- OS: Windows / macOS / Linux (the GUI is based on Tkinter / CustomTkinter and needs a graphical environment)

### Installing dependencies

Most dependencies install directly with pip:

```bash
pip install -r requirements.txt
```

Contents of `requirements.txt`:

```text
numpy>=1.24
pandas>=2.0
pyarrow>=14.0
polars>=0.20
customtkinter>=5.2
psutil>=5.9          # optional: memory-usage monitoring
```

**About GDAL (Tool 1 only)** — `geoparquet_converter.py` depends on GDAL/OGR, and needs **GDAL ≥ 3.6** to enable fast Arrow-based streaming. Installing GDAL via pip often fails because of missing system libraries, so **conda is recommended**:

```bash
conda install -c conda-forge "gdal>=3.6" pyarrow numpy
```

> On Linux, if `tkinter` is missing, install the system package, e.g. on Debian/Ubuntu: `sudo apt install python3-tk`.

### Running

Each tool is a standalone GUI program — just run it:

```bash
python geoparquet_converter.py
python parquet_field_calculator.py
python flood_ead_calculator.py
```

---

## Tool 1 — GeoParquet Converter (GDB ⇄ Parquet)

A graphical tool for bidirectional conversion between **ESRI File Geodatabase (`.gdb`)** and **Apache Parquet**.

### Features

- **GDB → Parquet**: export all attribute fields of a feature layer to Parquet.
- **Parquet → GDB**: rebuild a Parquet file that contains coordinate columns (e.g. `x`/`y` or `lon`/`lat`) into a GDB point feature layer, with a configurable projection (EPSG).
- **Streaming for very large data**: reads in batches via GDAL's Arrow data stream (`GetArrowStreamAsNumPy`), keeping memory usage in check.
- **Pre-conversion field audit**: before conversion, lists every attribute field and its type mapping (OGR type → Arrow type), ensuring that **all fields are captured — including fields produced by raster zonal extraction batches** — while geometry/system fields are explicitly listed as "skipped".
- **Post-conversion verification**: after conversion, compares the *expected* field set against the field set *actually written* to the Parquet file, clearly reporting any missing or extra fields.
- **Real-time progress monitoring**: sliding-window instantaneous speed, average speed, elapsed time, and estimated time remaining (ETA).
- **Parquet quick-look**: read and summarize the fields, row count, format version, and other metadata of any Parquet file.

### Type mapping

OGR field types are mapped to Arrow/Parquet types per the table below (list types, dates/times, etc. are converted to strings for robustness):

| OGR type | Arrow type |
|---|---|
| Integer | int32 |
| Integer64 | int64 |
| Real | float64 |
| String / WideString | string |
| Binary | binary |
| Date / Time / DateTime | string |
| All list types | string |

### Steps (GDB → Parquet)

1. Select the input `.gdb` folder;
2. Select the layer to convert (the program lists all layers automatically);
3. Specify the output `.parquet` path;
4. Click "Start" — review the field-audit report first, then wait for the post-conversion verification result.

---

## Tool 2 — Parquet Field Calculator

A "field calculator" for very large Parquet files. It is comparable to the field calculator in GIS software, but uses **Polars lazy evaluation (LazyFrame)** under the hood, so it can apply expressions to hundreds of millions of rows without exhausting memory.

### Features

- **Field analysis**: after loading a file, automatically lists every field, its type, and sample values, flagging numeric vs. text fields.
- **Expression calculation**: reference columns with `[field_name]`; supports arithmetic, exponentiation, and common math functions, writing the result into a new field.
- **Field management**: add, delete, rename, and drag-to-reorder fields.
- **Preview**: preview the first N rows of the result at any time.
- **High-compression output**: streams the result out with `zstd` (level 3) compression (`sink_parquet`), suitable for very large files.

### Expression syntax

| Element | Syntax | Notes |
|---|---|---|
| Field reference | `[depth_100yr]` | Wrap the field name in square brackets |
| Operators | `+  -  *  /  ^` | `^` is automatically turned into exponentiation |
| Math functions | `abs, sqrt, log, ln, log10, exp, sin, cos, tan, ceil, floor, round, sign` | Case-insensitive |
| Two-argument functions | `min(a, b)`, `max(a, b)` | Element-wise min/max |

**Example — normalize raw water depth (in metres) to 0–1**, assuming a saturation depth of 5 m:

```text
min([depth_100yr] / 5.0, 1.0)
```

**Example — build a log-scaled exposure field**:

```text
log10([population] + 1) / 6.0
```

> This step is commonly used before moving on to Tool 3, to **scale all per-return-period raw depth columns to [0, 1]** — which is a prerequisite of the EAD calculation (see below).

### Engine notes

Expressions are first translated into Polars expressions and then executed (for example, `[a] + sqrt([b])` → `pl.col("a") + pl.col("b").sqrt()`). The validation step checks that parentheses/brackets are balanced and that referenced field names exist.

---

## Tool 3 — Flood EAD Calculator

This tool is the **analytical core** of the toolkit. Starting from "normalized water depths at different return periods," it computes, for each spatial unit (grid cell / feature):

1. an **Expected Annual Damage index `Hazard_Index_EAD`** (0–1);
2. a **composite flood risk index `Risk_Index`** (0–1), synthesized from hazard, exposure, and vulnerability.

It uses **chunked streaming processing** to support very large datasets in the 30–40 GB range. Through the GUI, the user **manually maps** the file's columns to their return periods, avoiding any hard-coded assumptions about column names.

### The EAD Methodology

**Expected Annual Damage (EAD)** is, in essence, the integral of "loss/hazard intensity under different probabilities of occurrence" over probability — giving the "expected loss averaged per year." This is the standard approach in international flood-risk assessment (see [References](#references)).

#### 1. From return period to annual exceedance probability (AEP)

For each return period $T_i$ (in years), the **Annual Exceedance Probability (AEP)** is:

$$p_i = \frac{1}{T_i}$$

For example, a 100-year event has $p = 1/100 = 0.01$ — a 1% probability each year of a flood at least that severe.

#### 2. The hazard-intensity curve $H(p)$

Let $H_i$ be the **normalized water depth** for the $i$-th return period, with values in **[0, 1]**. Arranging these points by ascending probability gives a "probability–hazard intensity" curve $H(p)$.

> ⚠️ **Key prerequisite**: this model treats the input depths as **already-normalized hazard intensities (0–1)**, not raw metres. Before using this tool, scale each per-return-period depth to [0, 1] with [Tool 2](#tool-2--parquet-field-calculator). The normalization constant has been verified in code to be `ead_max = 1.0`, so the resulting EAD naturally falls within [0, 1].

#### 3. Boundary extension

To integrate over the full probability interval $[0, 1]$, both ends of the curve are **extended flat**:

- at $p = 0$ (i.e. $T \to \infty$, the rarest extreme event), the hazard intensity takes the value of the **longest** return period;
- at $p = 1$ (i.e. $T = 1$, an event every year), the hazard intensity takes the value of the **shortest** return period.

The probability axis is thus extended to $p_{\text{ext}} = [\,0,\ p_1,\ p_2,\ \dots,\ p_n,\ 1\,]$.

#### 4. Trapezoidal integration

EAD is obtained by integrating $H(p)$ over $[0, 1]$ with the **trapezoidal rule**:

$$\text{EAD} = \int_0^1 H(p)\,\mathrm{d}p \;\approx\; \sum_{k} \frac{H_k + H_{k+1}}{2}\,\big(p_{k+1} - p_k\big)$$

Because the probability axis spans 1 and the hazard intensity lies in [0, 1], the resulting EAD is the normalized `Hazard_Index_EAD`, finally clipped to [0, 1].

---

### Worked Example (step-by-step hand calculation)

Below is a complete walk-through using a **minimal example**. All the numbers were verified by actually running this repository's EAD engine and can be reproduced exactly.

**Given**

- Return periods $T = [10,\ 50,\ 100]$ years;
- The normalized water depths of one grid cell (entered in the column order of $T$):

| Return period $T$ | 10 yr | 50 yr | 100 yr |
|---|---|---|---|
| Normalized depth $H$ | 0.2 | 0.5 | 0.8 |

(Consistent with physical intuition: the rarer the event, the deeper the water.)

**Step 1 — convert to AEP and sort by ascending probability**

$p = 1/T = [0.1,\ 0.02,\ 0.01]$; sorted ascending:

| AEP $p$ | 0.01 | 0.02 | 0.10 |
|---|---|---|---|
| Return period $T$ | 100 | 50 | 10 |
| Depth $H$ | 0.8 | 0.5 | 0.2 |

**Step 2 — extend flat to $p=0$ and $p=1$**

$$p_{\text{ext}} = [\,0,\ 0.01,\ 0.02,\ 0.10,\ 1.00\,]$$
$$H_{\text{ext}} = [\,0.8,\ 0.8,\ 0.5,\ 0.2,\ 0.2\,]$$

(Left end padded with 0.8 = the longest-return-period depth; right end padded with 0.2 = the shortest-return-period depth.)

**Step 3 — segment-by-segment trapezoidal sum**

| Segment | $p$ interval | $\Delta p$ | $H_{\text{left}}$ | $H_{\text{right}}$ | mean $\bar H$ | area $\bar H \cdot \Delta p$ |
|---|---|---|---|---|---|---|
| 1 | 0 → 0.01 | 0.01 | 0.8 | 0.8 | 0.80 | 0.0080 |
| 2 | 0.01 → 0.02 | 0.01 | 0.8 | 0.5 | 0.65 | 0.0065 |
| 3 | 0.02 → 0.10 | 0.08 | 0.5 | 0.2 | 0.35 | 0.0280 |
| 4 | 0.10 → 1.00 | 0.90 | 0.2 | 0.2 | 0.20 | 0.1800 |
| **Total** | | | | | | **0.2225** |

$$\boxed{\ \text{EAD} = \texttt{Hazard\_Index\_EAD} = 0.2225\ }$$

**An important insight**: segment 4 (from $p = 0.10$ to $p = 1.00$) contributes $0.18 / 0.2225 \approx 81\%$ of the EAD. In other words, **frequent, shallow inundation dominates the expected annual damage** — and this is precisely the value of EAD over "looking only at the 100-year extreme event": although a rare deep-water event causes a large single loss, its very low probability means it contributes less to the *annual expectation* than the more frequent small-to-medium events.

---

### Composite Risk Index Example

Once hazard is computed, the tool further synthesizes a **composite flood risk index** using the classic "risk triangle" (Hazard × Exposure × Vulnerability) in **geometric-mean** form:

$$\text{Risk} = \big(\,\text{Hazard} \times \text{Exposure} \times \text{Vulnerability}\,\big)^{1/3}$$

where all three factors are normalized indicators in [0, 1]. A property of the geometric mean is that **if any factor is 0, the risk is 0** (for example, a place with no population and no asset exposure has zero risk no matter how deep the water).

**Continuing the example above**, let:

- Hazard = the EAD from the previous step = 0.2225
- Exposure = 0.6
- Vulnerability = 0.5

then:

$$\text{product} = 0.2225 \times 0.6 \times 0.5 = 0.066750$$
$$\boxed{\ \texttt{Risk\_Index} = 0.066750^{1/3} \approx 0.4056\ }$$

---

### Advanced Example (the default 7 return periods)

The tool's default return periods are $T = [10, 20, 50, 75, 100, 200, 500]$. The table below contrasts two typical units (numbers again verified by the engine):

| Unit | Normalized depths per return period (10→500 yr) | EAD |
|---|---|---|
| A (broadly flood-prone, depth rising with rarity) | `0.10, 0.15, 0.25, 0.30, 0.40, 0.55, 0.70` | **0.1109** |
| B (only extreme events flood) | `0.00, 0.00, 0.00, 0.05, 0.10, 0.20, 0.40` | **0.0029** |

Note that unit B's depths at the 100- and 500-year events are close to those of unit A, but because frequent events (10–50 yr) barely flood it, its EAD is only about 1/38 of A's. This again confirms that "annual expected damage is dominated by frequent events."

---

### Input / Output Data Format

The **input Parquet** should be a table of "one row per spatial unit (grid cell / feature)," containing at least:

- the **normalized water-depth columns** for each return period (in [0, 1]); column names are arbitrary and are mapped to return periods manually in the GUI;
- optionally an `Exposure_Index` column (in [0, 1]) — exposure;
- optionally a `Vulnerability_Index` column (in [0, 1]) — vulnerability.

The **output Parquet** keeps all original fields and **adds two columns**:

| New field | Type | Meaning |
|---|---|---|
| `Hazard_Index_EAD` | float32 | Expected annual damage index (0–1) |
| `Risk_Index` | float32 | Composite flood risk index (0–1) |

### Steps

1. Select the input `.parquet` file → click "Analyze Input File" to analyze the columns;
2. In the field-mapping dialog that appears, map each water-depth column in the file to its return period (you can freely add/remove return-period rows), and specify the exposure and vulnerability columns;
3. Set the output path and the chunk size (default 500,000 rows per chunk);
4. Click "Validate," then start processing;
5. When processing finishes, you get a new file with `Hazard_Index_EAD` and `Risk_Index`.

---

## Notes & Caveats

- **Depths must be normalized to [0, 1] first.** This is the easiest pitfall with the EAD tool: the model treats inputs as normalized hazard intensities. If you feed in raw metres, anything above 1 will be clipped and the result will be distorted. Do the scaling in Tool 2 first.
- **The mapping between return periods and columns** is set by the GUI mapping, not by hard-coded column names — a misaligned mapping leads directly to wrong results, so verify it carefully.
- **The "weakest-link" effect of the geometric mean**: in the composite risk index, any factor being 0 drives the risk to 0. This is intentional (no exposure means no risk), but keep it in mind during analysis.
- **GDAL installation**: Tool 1 is sensitive to the GDAL version (≥ 3.6 is recommended, installed via conda); otherwise it may fall back to slower feature-by-feature reading or be unable to enable the Arrow stream.
- **Memory and chunking**: when processing very large files, reduce the chunk size to lower peak memory; the tool includes optional memory-usage logging (requires `psutil`).

---

## References

EAD methodology references (as cited in the calculation engine):

1. Meyer, V., et al. (2009). *Integrated Environmental Assessment and Management*, 5(1), 17–26.
2. De Moel, H., et al. (2015). *Mitigation and Adaptation Strategies for Global Change*, 20(6), 865–890.
3. Wing, O. E. J., et al. (2022). *Nature Climate Change*, 12, 156–162.

---

## License

It is recommended to add an open-source license (such as MIT). The bundled `LICENSE` file contains placeholders — fill in your own name/organization and year before publishing.

---

*This toolkit is released as a combination of graphical interfaces and modular calculation engines: ready to use by point-and-click, and easy to reuse its core algorithms inside your own data pipelines.*
