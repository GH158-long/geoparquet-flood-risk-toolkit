#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoParquet Converter
====================
A tool for bidirectional conversion between ESRI Geodatabase (GDB) and Apache Parquet format.

Features:
- Convert GDB feature layers to Parquet files
- Convert Parquet files back to GDB feature layers
- Support for large datasets with batch processing
- Real-time progress monitoring
- Detailed field and data inspection
- Pre-conversion field audit (ensures ALL fields, including raster-extracted batches, are captured)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import queue
import os
import time
import traceback
from collections import deque
from datetime import datetime

try:
    from osgeo import ogr, gdal, osr
    import pyarrow as pa
    import pyarrow.parquet as pq
    import numpy as np

    gdal.UseExceptions()
    GDAL_VERSION = gdal.VersionInfo('VERSION_NUM')
    GDAL_VERSION_STR = gdal.VersionInfo('RELEASE_NAME')
    HAS_ARROW = int(GDAL_VERSION) >= 3060000
    print(f"GDAL {GDAL_VERSION_STR} | Arrow Support: {HAS_ARROW}")
except ImportError as e:
    print(f"Missing library: {e}")
    HAS_ARROW = False
    GDAL_VERSION_STR = "Unknown"


# ============================================================================
# Theme Configuration
# ============================================================================

class Theme:
    """GUI Color Theme Configuration"""

    PRIMARY = '#1a73e8'
    PRIMARY_DARK = '#1557b0'
    PRIMARY_LIGHT = '#e8f0fe'

    BG_MAIN = '#f8f9fa'
    BG_CARD = '#ffffff'
    BG_DARK = '#202124'
    BG_LOG = '#1e1e1e'

    TEXT_PRIMARY = '#202124'
    TEXT_SECONDARY = '#5f6368'
    TEXT_MUTED = '#80868b'
    TEXT_LIGHT = '#ffffff'

    SUCCESS = '#34a853'
    WARNING = '#fbbc04'
    ERROR = '#ea4335'
    INFO = '#4285f4'

    BORDER = '#dadce0'
    BORDER_LIGHT = '#e8eaed'

    PROGRESS_BG = '#e8eaed'
    PROGRESS_FG = '#1a73e8'


class Icons:
    """Emoji Icon Definitions"""

    FOLDER = "📁"
    FILE = "📄"
    SAVE = "💾"

    PLAY = "▶️"
    STOP = "⏹️"

    SUCCESS = "✅"
    ERROR = "❌"
    WARNING = "⚠️"
    INFO = "ℹ️"
    CHECK = "✓"

    ROCKET = "🚀"
    CLOCK = "⏱️"
    CHART = "📊"
    GEAR = "⚙️"

    ARROW = "→"
    BULLET = "•"
    LAYER = "📑"
    DATA = "📋"
    STATS = "📈"
    CONVERT = "🔄"
    VIEW = "👁️"
    CLEAR = "🗑️"
    REVERSE = "🔁"
    POINT = "📍"
    SCAN = "🔍"


# ============================================================================
# Speed Tracker
# ============================================================================

class SpeedTracker:
    """Sliding window speed tracker"""

    def __init__(self, window_size=10):
        self.window = deque(maxlen=window_size)
        self.total_processed = 0
        self.start_time = time.time()

    def update(self, count):
        now = time.time()
        self.window.append((now, count))
        self.total_processed += count

    def get_speed(self):
        if len(self.window) < 2:
            elapsed = time.time() - self.start_time
            return self.total_processed / elapsed if elapsed > 0 else 0

        t1, _ = self.window[0]
        t2, _ = self.window[-1]
        dt = t2 - t1
        dc = sum(x[1] for x in self.window)
        return dc / dt if dt > 0 else 0

    def get_avg_speed(self):
        elapsed = time.time() - self.start_time
        return self.total_processed / elapsed if elapsed > 0 else 0


# ============================================================================
# OGR type helpers
# ============================================================================

# Map OGR field type integer → (pyarrow type, type label string)
OGR_TYPE_MAP = {
    ogr.OFTInteger:      (pa.int32(),   "Integer"),
    ogr.OFTInteger64:    (pa.int64(),   "Integer64"),
    ogr.OFTReal:         (pa.float64(), "Real"),
    ogr.OFTString:       (pa.string(),  "String"),
    ogr.OFTWideString:   (pa.string(),  "WideString"),
    ogr.OFTBinary:       (pa.binary(),  "Binary"),
    ogr.OFTDate:         (pa.string(),  "Date"),
    ogr.OFTTime:         (pa.string(),  "Time"),
    ogr.OFTDateTime:     (pa.string(),  "DateTime"),
    ogr.OFTIntegerList:  (pa.string(),  "IntegerList→String"),
    ogr.OFTInteger64List:(pa.string(),  "Integer64List→String"),
    ogr.OFTRealList:     (pa.string(),  "RealList→String"),
    ogr.OFTStringList:   (pa.string(),  "StringList→String"),
}

# Geometry-type field sub-types to skip (not used for regular attributes)
GEOMETRY_FIELD_TYPES = {ogr.OFTBinary}  # geometry stored as binary gets handled separately

def _ogr_to_arrow_type(ogr_type):
    """Return (pa_type, label). Unknown types default to string."""
    return OGR_TYPE_MAP.get(ogr_type, (pa.string(), f"OGRType{ogr_type}→String"))


def _is_geometry_column_name(name: str) -> bool:
    """
    Return True only for well-known OGR internal geometry column names.
    Uses exact matching (case-insensitive) so user attribute fields are never dropped.
    """
    return name.upper() in {"OGC_FID", "FID", "SHAPE", "GEOMETRY", "GEOM", "THE_GEOM"}


# ============================================================================
# GDB to Parquet Converter Engine
# ============================================================================

class GDBConverter:
    """GDB to Parquet Converter Engine"""

    def __init__(self, log_callback=None, progress_callback=None):
        self.log_callback = log_callback
        self.progress_callback = progress_callback
        self.stop_flag = False
        self.speed_tracker = None

    def log(self, msg, level="INFO"):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        full_msg = f"[{ts}] {msg}"
        if self.log_callback:
            self.log_callback(full_msg, level)
        print(full_msg)

    def format_time(self, seconds):
        if seconds < 0:
            return "Calculating..."
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        elif m > 0:
            return f"{m}m {s}s"
        else:
            return f"{s}s"

    def format_number(self, n):
        if n >= 1e9:
            return f"{n / 1e9:.2f}B"
        elif n >= 1e6:
            return f"{n / 1e6:.2f}M"
        elif n >= 1e3:
            return f"{n / 1e3:.1f}K"
        return str(int(n))

    def update_progress(self, current, total, stage=""):
        if self.progress_callback and self.speed_tracker:
            speed = self.speed_tracker.get_speed()
            avg_speed = self.speed_tracker.get_avg_speed()
            pct = (current / total * 100) if total > 0 else 0
            remaining = total - current
            eta = remaining / avg_speed if avg_speed > 0 else -1
            elapsed = time.time() - self.speed_tracker.start_time
            self.progress_callback(pct, current, total, speed, avg_speed, eta, elapsed, stage)

    # ------------------------------------------------------------------
    # Layer discovery helpers
    # ------------------------------------------------------------------

    def _open_gdb(self, gdb_path, update=False):
        """Open a GDB with FileGDB or OpenFileGDB driver."""
        mode = 1 if update else 0
        for drv_name in ("FileGDB", "OpenFileGDB"):
            drv = ogr.GetDriverByName(drv_name)
            if drv:
                ds = drv.Open(gdb_path, mode)
                if ds:
                    return ds
        raise Exception(f"Cannot open GDB (no suitable driver or bad path): {gdb_path}")

    def get_layers(self, gdb_path):
        ds = self._open_gdb(gdb_path)
        layers = [ds.GetLayerByIndex(i).GetName() for i in range(ds.GetLayerCount())]
        ds = None
        return layers

    def get_layer_info(self, gdb_path, layer_name):
        ds = self._open_gdb(gdb_path)
        layer = ds.GetLayerByName(layer_name)
        if layer is None:
            ds = None
            raise Exception(f"Layer not found: {layer_name}")
        layer_defn = layer.GetLayerDefn()

        fields = []
        for i in range(layer_defn.GetFieldCount()):
            fd = layer_defn.GetFieldDefn(i)
            fields.append({
                'index': i,
                'name': fd.GetName(),
                'type': fd.GetType(),
                'type_name': fd.GetTypeName(),
                'width': fd.GetWidth(),
                'precision': fd.GetPrecision()
            })

        feature_count = layer.GetFeatureCount()
        ds = None
        return {
            'fields': fields,
            'field_count': len(fields),
            'feature_count': feature_count
        }

    # ------------------------------------------------------------------
    # Pre-conversion field audit  ← NEW
    # ------------------------------------------------------------------

    def _audit_fields(self, gdb_path, layer_name):
        """
        Comprehensive pre-conversion field audit.
        Returns (attr_fields, skipped_fields, feature_count).

        attr_fields  – list of dicts for fields that WILL be converted
        skipped_fields – list of dicts for geometry/system columns that are skipped
        """
        ds = self._open_gdb(gdb_path)
        layer = ds.GetLayerByName(layer_name)
        layer_defn = layer.GetLayerDefn()
        feature_count = layer.GetFeatureCount()

        # --- regular (attribute) fields ---
        attr_fields = []
        skipped_fields = []

        for i in range(layer_defn.GetFieldCount()):
            fd = layer_defn.GetFieldDefn(i)
            name = fd.GetName()
            ogr_type = fd.GetType()
            pa_type, label = _ogr_to_arrow_type(ogr_type)

            field_dict = {
                'index': i,
                'name': name,
                'ogr_type': ogr_type,
                'ogr_type_name': fd.GetTypeName(),
                'width': fd.GetWidth(),
                'precision': fd.GetPrecision(),
                'arrow_type': pa_type,
                'arrow_label': label,
            }
            attr_fields.append(field_dict)

        # --- geometry fields (OGR geometry columns) ---
        for i in range(layer_defn.GetGeomFieldCount()):
            gfd = layer_defn.GetGeomFieldDefn(i)
            skipped_fields.append({
                'index': i,
                'name': gfd.GetName() or "(geometry)",
                'reason': "Geometry column – skipped"
            })

        ds = None
        return attr_fields, skipped_fields, feature_count

    def _print_field_audit(self, attr_fields, skipped_fields, feature_count):
        """Log the pre-conversion field audit report."""
        self.log("", "INFO")
        self.log("=" * 90, "HEADER")
        self.log(f"  PRE-CONVERSION FIELD AUDIT  —  {len(attr_fields)} attribute fields detected", "HEADER")
        self.log("=" * 90, "HEADER")
        self.log(f"  Total Features : {feature_count:,}", "INFO")
        self.log(f"  Attribute Fields (WILL be converted) : {len(attr_fields)}", "SUCCESS")
        self.log(f"  Geometry/System Fields (skipped)     : {len(skipped_fields)}", "WARNING")
        self.log("-" * 90, "INFO")

        # Header row
        self.log(
            f"  {'#':<5} {'Field Name':<45} {'OGR Type':<18} {'Arrow Type':<18} {'W':<6} {'P':<4}",
            "INFO"
        )
        self.log("-" * 90, "INFO")

        for f in attr_fields:
            self.log(
                f"  {f['index']+1:<5} {f['name']:<45} {f['ogr_type_name']:<18} "
                f"{str(f['arrow_type']):<18} {f['width']:<6} {f['precision']:<4}",
                "DETAIL"
            )

        if skipped_fields:
            self.log("-" * 90, "INFO")
            self.log("  SKIPPED (geometry/system):", "WARNING")
            for f in skipped_fields:
                self.log(f"    • {f['name']}  — {f['reason']}", "WARNING")

        self.log("=" * 90, "HEADER")
        self.log("", "INFO")

    # ------------------------------------------------------------------
    # Post-conversion field verification  ← NEW
    # ------------------------------------------------------------------

    def _verify_output(self, output_path, expected_fields):
        """
        Compare expected field list against what ended up in the Parquet file.
        Log any discrepancies clearly.
        """
        self.log("", "INFO")
        self.log("=" * 90, "HEADER")
        self.log("  POST-CONVERSION FIELD VERIFICATION", "HEADER")
        self.log("=" * 90, "HEADER")

        try:
            schema = pq.read_schema(output_path)
            parquet_names = set(f.name for f in schema)
            expected_names = set(f['name'] for f in expected_fields)

            ok = expected_names == parquet_names
            missing = expected_names - parquet_names
            extra = parquet_names - expected_names

            self.log(f"  Expected fields : {len(expected_names)}", "INFO")
            self.log(f"  Parquet fields  : {len(parquet_names)}", "INFO")

            if missing:
                self.log(f"  ⚠ MISSING from Parquet ({len(missing)}):", "ERROR")
                for n in sorted(missing):
                    self.log(f"      ✗  {n}", "ERROR")
            else:
                self.log("  ✓  All expected fields are present in Parquet", "SUCCESS")

            if extra:
                self.log(f"  ℹ Extra fields in Parquet (not in source schema) ({len(extra)}):", "WARNING")
                for n in sorted(extra):
                    self.log(f"      +  {n}", "WARNING")

            if ok:
                self.log("  VERIFICATION PASSED — field counts match exactly", "SUCCESS")
            else:
                self.log("  VERIFICATION FAILED — field mismatch detected", "ERROR")

            self.log("=" * 90, "HEADER")
            return ok

        except Exception as e:
            self.log(f"  Verification error: {e}", "ERROR")
            return False

    # ------------------------------------------------------------------
    # Main convert entry point
    # ------------------------------------------------------------------

    def convert(self, gdb_path, layer_name, output_path, chunk_size=1000000, log_interval=10000):
        """Convert GDB layer to Parquet format"""
        self.stop_flag = False
        self.speed_tracker = SpeedTracker(window_size=20)
        start_time = time.time()

        self.log("=" * 80, "HEADER")
        self.log("GDB to Parquet Conversion Started", "HEADER")
        self.log("=" * 80, "HEADER")
        self.log(f"Input GDB    : {gdb_path}", "INFO")
        self.log(f"Layer        : {layer_name}", "INFO")
        self.log(f"Output       : {output_path}", "INFO")
        self.log(f"Batch Size   : {chunk_size:,} rows", "INFO")
        self.log(f"Log Interval : {log_interval:,} rows", "INFO")

        # ── Pre-conversion field audit ──────────────────────────────────
        self.log("", "INFO")
        self.log(f"{Icons.SCAN} Running pre-conversion field audit...", "INFO")
        attr_fields, skipped_fields, total_features = self._audit_fields(gdb_path, layer_name)
        self._print_field_audit(attr_fields, skipped_fields, total_features)

        if not attr_fields:
            self.log("ERROR: No attribute fields found in layer!", "ERROR")
            return False

        self.log(f"Total Features: {total_features:,} rows", "INFO")
        self.log(f"Estimated Batches: {(total_features + chunk_size - 1) // chunk_size}", "INFO")

        # ── Try conversion methods ──────────────────────────────────────
        success = False

        if HAS_ARROW and not success:
            self.log("Trying Method 1: GDAL Native Arrow Export", "INFO")
            try:
                success = self._convert_arrow_native(
                    gdb_path, layer_name, output_path,
                    attr_fields, total_features, chunk_size, log_interval
                )
            except Exception as e:
                self.log(f"Arrow method failed: {e}", "WARNING")
                self.log(traceback.format_exc(), "WARNING")
                success = False

        if not success:
            self.log("Using Method 2: Optimized Batch Reading", "INFO")
            try:
                success = self._convert_optimized(
                    gdb_path, layer_name, output_path,
                    attr_fields, total_features, chunk_size, log_interval
                )
            except Exception as e:
                self.log(f"Optimized method failed: {e}", "ERROR")
                self.log(traceback.format_exc(), "ERROR")
                success = False

        elapsed = time.time() - start_time

        if success:
            self.log("", "SUCCESS")
            self.log("=" * 80, "SUCCESS")
            self.log("Conversion Complete!", "SUCCESS")
            self.log("-" * 80, "SUCCESS")

            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                self.log(
                    f"File Size : {file_size / (1024**3):.2f} GB "
                    f"({file_size / (1024**2):,.0f} MB)",
                    "INFO"
                )

            self.log(f"Total Time    : {self.format_time(elapsed)}", "INFO")
            if self.speed_tracker:
                self.log(f"Average Speed : {self.speed_tracker.get_avg_speed():,.0f} rows/sec", "INFO")
            self.log("=" * 80, "SUCCESS")

            # Post-conversion verification
            self._verify_output(output_path, attr_fields)

            self.log("", "INFO")
            self._summarize_parquet(output_path)

        return success

    # ------------------------------------------------------------------
    # Method 1 – GDAL Arrow native export (fixed)
    # ------------------------------------------------------------------

    def _convert_arrow_native(self, gdb_path, layer_name, output_path,
                               attr_fields, total_features, chunk_size, log_interval):
        """
        Use GDAL's native Arrow stream export.

        Fix: build schema from the OGR layer definition (attr_fields), not from
        the first Arrow batch. This ensures every field—including those that are
        all-NULL in the first batch—appears in the output schema.
        """
        ds = self._open_gdb(gdb_path)
        layer = ds.GetLayerByName(layer_name)

        if not hasattr(layer, 'GetArrowStreamAsNumPy'):
            ds = None
            raise Exception("GDAL version does not support GetArrowStreamAsNumPy")

        self.log("Using GDAL Arrow native export...", "INFO")

        # Build a definitive schema from the audited field list
        # (not from the first Arrow batch, which may omit all-NULL fields)
        authoritative_names = [f['name'] for f in attr_fields]
        authoritative_types = {f['name']: f['arrow_type'] for f in attr_fields}
        authoritative_schema = pa.schema(
            [pa.field(f['name'], f['arrow_type'], nullable=True) for f in attr_fields]
        )

        self.log(f"Authoritative schema: {len(attr_fields)} fields", "INFO")

        stream = layer.GetArrowStreamAsNumPy(options=['INCLUDE_FID=NO'])

        writer = None
        processed = 0
        batch_num = 0

        for batch in stream:
            if self.stop_flag:
                break

            batch_num += 1
            if not batch:
                continue

            # Determine batch size from any column present
            first_col = next(iter(batch.values()), None)
            batch_size = len(first_col) if first_col is not None else 0
            if batch_size == 0:
                continue

            # Build arrays for ALL authoritative attribute fields.
            # If a field is absent from this Arrow batch (can happen with
            # certain GDAL versions), fill with nulls.
            arrays = []
            for fname in authoritative_names:
                pa_type = authoritative_types[fname]
                raw = batch.get(fname)
                if raw is None:
                    # Field missing from this batch → fill with null
                    arrays.append(pa.nulls(batch_size, type=pa_type))
                else:
                    try:
                        arr = pa.array(raw, type=pa_type)
                    except Exception:
                        # Type cast failed → fall back to cast-through-string
                        try:
                            str_arr = [str(v) if v is not None else None for v in raw]
                            arr = pa.array(str_arr, type=pa.string()).cast(pa_type)
                        except Exception:
                            str_arr = [str(v) if v is not None else None for v in raw]
                            arr = pa.array(str_arr, type=pa.string())
                            authoritative_schema = self._update_schema_to_string(
                                authoritative_schema, fname
                            )
                    arrays.append(arr)

            table = pa.Table.from_arrays(arrays, schema=authoritative_schema)

            if writer is None:
                writer = pq.ParquetWriter(output_path, authoritative_schema, compression='snappy')

            writer.write_table(table)

            processed += batch_size
            self.speed_tracker.update(batch_size)

            speed = self.speed_tracker.get_speed()
            avg_speed = self.speed_tracker.get_avg_speed()
            pct = processed / total_features * 100 if total_features > 0 else 0
            eta = (total_features - processed) / avg_speed if avg_speed > 0 else 0

            self.log(
                f"Batch {batch_num:>5} | "
                f"Size: {batch_size:>10,} | "
                f"Progress: {processed:>12,}/{total_features:,} ({pct:>5.1f}%) | "
                f"Speed: {speed:>10,.0f}/s | "
                f"ETA: {self.format_time(eta)}",
                "INFO"
            )
            self.update_progress(processed, total_features, f"Batch {batch_num}")

        if writer:
            writer.close()
        ds = None
        return processed > 0

    def _update_schema_to_string(self, schema, field_name):
        """Return a new schema where field_name is cast to string."""
        new_fields = []
        for f in schema:
            if f.name == field_name:
                new_fields.append(pa.field(field_name, pa.string(), nullable=True))
            else:
                new_fields.append(f)
        return pa.schema(new_fields)

    # ------------------------------------------------------------------
    # Method 2 – Optimised batch reading (fixed)
    # ------------------------------------------------------------------

    def _convert_optimized(self, gdb_path, layer_name, output_path,
                            attr_fields, total_features, chunk_size, log_interval):
        """
        Feature-by-feature batch reading method.

        Fix: schema is taken from `attr_fields` (the audited field list) so
        every field—even those added by later raster-extraction batches—is
        captured, even if they are all-NULL for many records.
        """
        ds = self._open_gdb(gdb_path)
        layer = ds.GetLayerByName(layer_name)

        # Build Arrow schema from the authoritative field list
        schema = pa.schema(
            [pa.field(f['name'], f['arrow_type'], nullable=True) for f in attr_fields]
        )
        field_names = [f['name'] for f in attr_fields]

        self.log(f"Schema built: {len(attr_fields)} fields", "SUCCESS")
        self.log("Starting data extraction...", "INFO")
        self.log("-" * 80, "INFO")

        writer = pq.ParquetWriter(
            output_path, schema, compression='snappy',
            use_dictionary=True, write_statistics=False
        )

        layer.ResetReading()

        processed = 0
        batch_num = 0
        batch_data = {f['name']: [] for f in attr_fields}
        last_log_count = 0
        last_log_time = time.time()

        while not self.stop_flag:
            feature = layer.GetNextFeature()
            if feature is None:
                break

            for fname in field_names:
                batch_data[fname].append(feature.GetField(fname))

            feature = None  # release immediately to reduce memory
            processed += 1

            if processed - last_log_count >= log_interval:
                self.speed_tracker.update(processed - last_log_count)

                now = time.time()
                interval_time = now - last_log_time
                interval_speed = (
                    (processed - last_log_count) / interval_time if interval_time > 0 else 0
                )
                avg_speed = self.speed_tracker.get_avg_speed()
                pct = processed / total_features * 100 if total_features > 0 else 0
                remaining = total_features - processed
                eta = remaining / avg_speed if avg_speed > 0 else 0
                elapsed = now - self.speed_tracker.start_time

                sample_vals = []
                for fname in field_names[:3]:
                    val = batch_data[fname][-1] if batch_data[fname] else None
                    sample_vals.append(f"{fname}={str(val)[:20] if val is not None else 'NULL'}")
                sample_str = " | ".join(sample_vals)

                self.log(
                    f"Row {processed:>12,}/{total_features:,} ({pct:>5.1f}%) | "
                    f"Speed: {interval_speed:>8,.0f}/s (avg: {avg_speed:>8,.0f}/s) | "
                    f"Elapsed: {self.format_time(elapsed)} | "
                    f"ETA: {self.format_time(eta)}",
                    "INFO"
                )
                self.log(f"    Sample: {sample_str}", "DETAIL")
                self.update_progress(processed, total_features, f"Row {processed:,}")

                last_log_count = processed
                last_log_time = now

            # Flush batch when full
            if len(batch_data[field_names[0]]) >= chunk_size:
                batch_num += 1
                batch_size = len(batch_data[field_names[0]])
                self.log(f">>> Writing batch {batch_num}: {batch_size:,} rows...", "INFO")
                table = self._to_arrow_table(batch_data, attr_fields, schema)
                writer.write_table(table)
                self.log(f"<<< Batch {batch_num} written", "SUCCESS")
                batch_data = {f['name']: [] for f in attr_fields}

        # Write remaining rows
        if batch_data[field_names[0]] and not self.stop_flag:
            batch_num += 1
            batch_size = len(batch_data[field_names[0]])
            self.log(f">>> Writing final batch {batch_num}: {batch_size:,} rows...", "INFO")
            table = self._to_arrow_table(batch_data, attr_fields, schema)
            writer.write_table(table)
            self.speed_tracker.update(batch_size)
            self.log("<<< Final batch written", "SUCCESS")

        writer.close()
        ds = None
        self.update_progress(processed, total_features, "Complete")
        return processed > 0

    def _to_arrow_table(self, batch_data, attr_fields, schema):
        """
        Convert a dict-of-lists to a PyArrow Table using the authoritative schema.

        Each field is converted according to its declared Arrow type with graceful
        fallback to string so that problematic values never abort the conversion.
        """
        arrays = []
        for f in attr_fields:
            fname = f['name']
            pa_type = f['arrow_type']
            data = batch_data[fname]

            try:
                if pa.types.is_integer(pa_type):
                    converted = []
                    for v in data:
                        if v is None:
                            converted.append(None)
                        else:
                            try:
                                converted.append(int(v))
                            except (TypeError, ValueError):
                                converted.append(None)
                    arrays.append(pa.array(converted, type=pa_type))

                elif pa.types.is_floating(pa_type):
                    converted = []
                    for v in data:
                        if v is None:
                            converted.append(None)
                        else:
                            try:
                                f_val = float(v)
                                converted.append(None if (f_val != f_val) else f_val)  # NaN → None
                            except (TypeError, ValueError):
                                converted.append(None)
                    arrays.append(pa.array(converted, type=pa.float64()))

                elif pa.types.is_binary(pa_type):
                    converted = [bytes(v) if v is not None else None for v in data]
                    arrays.append(pa.array(converted, type=pa.binary()))

                else:
                    # String and everything else
                    converted = [str(v) if v is not None else None for v in data]
                    arrays.append(pa.array(converted, type=pa.string()))

            except Exception as e:
                self.log(
                    f"    Type conversion warning for field '{fname}' "
                    f"(type={pa_type}): {e} — falling back to string",
                    "WARNING"
                )
                converted = [str(v) if v is not None else None for v in data]
                arrays.append(pa.array(converted, type=pa.string()))

        return pa.Table.from_arrays(arrays, schema=schema)

    # ------------------------------------------------------------------
    # Parquet summary
    # ------------------------------------------------------------------

    def _summarize_parquet(self, path):
        """Detailed Parquet file summary."""
        self.log("=" * 80, "HEADER")
        self.log("Parquet File Summary", "HEADER")
        self.log("=" * 80, "HEADER")

        try:
            meta = pq.read_metadata(path)
            schema = pq.read_schema(path)
            file_size = os.path.getsize(path)

            self.log(f"File Path      : {path}", "INFO")
            self.log(
                f"File Size      : {file_size / (1024**3):.2f} GB "
                f"({file_size / (1024**2):,.0f} MB)",
                "INFO"
            )
            self.log(f"Format Version : {meta.format_version}", "INFO")
            self.log(f"Created By     : {meta.created_by}", "INFO")
            self.log("-" * 80, "INFO")
            self.log(f"Total Rows     : {meta.num_rows:,}", "INFO")
            self.log(f"Total Columns  : {meta.num_columns}", "INFO")
            self.log(f"Row Groups     : {meta.num_row_groups}", "INFO")
            self.log("-" * 80, "INFO")

            self.log("Row Group Details:", "INFO")
            for i in range(min(meta.num_row_groups, 10)):
                rg = meta.row_group(i)
                self.log(
                    f"  Group {i+1}: {rg.num_rows:,} rows, "
                    f"{rg.total_byte_size / (1024**2):.1f} MB",
                    "DETAIL"
                )
            if meta.num_row_groups > 10:
                self.log(f"  ... {meta.num_row_groups} total groups", "INFO")

            self.log("-" * 80, "INFO")
            self.log("Field List:", "INFO")
            self.log(f"{'#':<6}{'Field Name':<45}{'Data Type':<25}{'Nullable':<10}", "INFO")
            self.log("-" * 80, "INFO")

            for i, field in enumerate(schema):
                nullable = "Yes" if field.nullable else "No"
                self.log(
                    f"{i+1:<6}{field.name:<45}{str(field.type):<25}{nullable:<10}",
                    "DETAIL"
                )

            self.log("-" * 80, "INFO")

            type_counts = {}
            for field in schema:
                t = str(field.type)
                type_counts[t] = type_counts.get(t, 0) + 1

            self.log("Data Type Statistics:", "INFO")
            for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
                self.log(f"  {t}: {c} columns", "DETAIL")

            self.log("-" * 80, "INFO")
            self.log("Data Sample (first 5 rows):", "INFO")

            pf = pq.ParquetFile(path)
            sample = pf.read_row_group(0).slice(0, 5).to_pandas()

            cols = list(sample.columns)[:8]
            header = " | ".join([f"{c[:12]:<12}" for c in cols])
            if len(sample.columns) > 8:
                header += " | ..."
            self.log(header, "INFO")
            self.log("-" * len(header), "INFO")

            for _, row in sample.iterrows():
                vals = []
                for c in cols:
                    v = row[c]
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        vals.append("NULL")
                    else:
                        vals.append(str(v)[:12])
                line = " | ".join([f"{v:<12}" for v in vals])
                if len(sample.columns) > 8:
                    line += " | ..."
                self.log(line, "DETAIL")

            self.log("=" * 80, "SUCCESS")
            self.log("File validation passed!", "SUCCESS")
            self.log("=" * 80, "SUCCESS")

        except Exception as e:
            self.log(f"Read failed: {e}", "ERROR")
            self.log(traceback.format_exc(), "ERROR")

    def stop(self):
        self.stop_flag = True
        self.log("Stopping...", "WARNING")


# ============================================================================
# Parquet to GDB Converter Engine (unchanged logic, minor cleanup)
# ============================================================================

class ParquetToGDBConverter:
    """Parquet to GDB Converter Engine"""

    def __init__(self, log_callback=None, progress_callback=None):
        self.log_callback = log_callback
        self.progress_callback = progress_callback
        self.stop_flag = False
        self.speed_tracker = None

    def log(self, msg, level="INFO"):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        full_msg = f"[{ts}] {msg}"
        if self.log_callback:
            self.log_callback(full_msg, level)
        print(full_msg)

    def format_time(self, seconds):
        if seconds < 0:
            return "Calculating..."
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        elif m > 0:
            return f"{m}m {s}s"
        else:
            return f"{s}s"

    def update_progress(self, current, total, stage=""):
        if self.progress_callback and self.speed_tracker:
            speed = self.speed_tracker.get_speed()
            avg_speed = self.speed_tracker.get_avg_speed()
            pct = (current / total * 100) if total > 0 else 0
            remaining = total - current
            eta = remaining / avg_speed if avg_speed > 0 else -1
            elapsed = time.time() - self.speed_tracker.start_time
            self.progress_callback(pct, current, total, speed, avg_speed, eta, elapsed, stage)

    def get_parquet_info(self, parquet_path):
        meta = pq.read_metadata(parquet_path)
        schema = pq.read_schema(parquet_path)

        fields = []
        for i, field in enumerate(schema):
            fields.append({
                'index': i,
                'name': field.name,
                'type': str(field.type),
                'nullable': field.nullable
            })

        return {
            'fields': fields,
            'field_count': len(fields),
            'row_count': meta.num_rows,
            'row_groups': meta.num_row_groups
        }

    def get_parquet_columns(self, parquet_path):
        schema = pq.read_schema(parquet_path)
        return [field.name for field in schema]

    def convert(self, parquet_path, gdb_path, layer_name, x_field, y_field,
                epsg_code=4326, chunk_size=100000, log_interval=10000):
        """Convert Parquet file to GDB point feature class"""
        self.stop_flag = False
        self.speed_tracker = SpeedTracker(window_size=20)
        start_time = time.time()

        self.log("=" * 80, "HEADER")
        self.log("Parquet to GDB Conversion Started", "HEADER")
        self.log("=" * 80, "HEADER")
        self.log(f"Input Parquet : {parquet_path}", "INFO")
        self.log(f"Output GDB    : {gdb_path}", "INFO")
        self.log(f"Layer Name    : {layer_name}", "INFO")
        self.log(f"X Field       : {x_field}", "INFO")
        self.log(f"Y Field       : {y_field}", "INFO")
        self.log(f"EPSG Code     : {epsg_code}", "INFO")
        self.log(f"Batch Size    : {chunk_size:,} rows", "INFO")
        self.log("-" * 80, "INFO")

        try:
            self.log("Analyzing Parquet file structure...", "INFO")
            info = self.get_parquet_info(parquet_path)
            total_rows = info['row_count']

            self.log("", "INFO")
            self.log("=" * 80, "HEADER")
            self.log(f"Field Details ({info['field_count']} fields)", "HEADER")
            self.log("-" * 80, "INFO")
            self.log(f"{'#':<6}{'Field Name':<40}{'Type':<25}{'Nullable':<10}", "INFO")
            self.log("-" * 80, "INFO")

            for f in info['fields']:
                nullable = "Yes" if f['nullable'] else "No"
                self.log(
                    f"{f['index']+1:<6}{f['name']:<40}{f['type']:<25}{nullable:<10}",
                    "DETAIL"
                )

            self.log("-" * 80, "INFO")
            self.log(f"Total Rows: {total_rows:,}", "INFO")
            self.log("=" * 80, "INFO")
            self.log("", "INFO")

            self.log("Setting up GDB...", "INFO")
            driver = ogr.GetDriverByName("FileGDB") or ogr.GetDriverByName("OpenFileGDB")
            if driver is None:
                raise Exception("FileGDB driver not available.")

            if os.path.exists(gdb_path):
                self.log(f"Opening existing GDB: {gdb_path}", "INFO")
                ds = driver.Open(gdb_path, 1)
                if ds is None:
                    raise Exception(f"Cannot open GDB for writing: {gdb_path}")
            else:
                self.log(f"Creating new GDB: {gdb_path}", "INFO")
                ds = driver.CreateDataSource(gdb_path)
                if ds is None:
                    raise Exception(f"Cannot create GDB: {gdb_path}")

            srs = osr.SpatialReference()
            srs.ImportFromEPSG(epsg_code)
            self.log(f"Spatial Reference: EPSG:{epsg_code}", "INFO")

            pf = pq.ParquetFile(parquet_path)
            schema = pf.schema_arrow

            existing_layer = ds.GetLayerByName(layer_name)
            if existing_layer:
                self.log(f"Layer '{layer_name}' already exists, deleting...", "WARNING")
                for i in range(ds.GetLayerCount()):
                    if ds.GetLayerByIndex(i).GetName() == layer_name:
                        ds.DeleteLayer(i)
                        break

            layer = ds.CreateLayer(layer_name, srs, ogr.wkbPoint)
            if layer is None:
                raise Exception(f"Cannot create layer: {layer_name}")

            self.log(f"Created layer: {layer_name}", "SUCCESS")
            self.log("Creating attribute fields...", "INFO")

            field_mapping = {}
            for field in schema:
                field_name = field.name
                pa_type = field.type

                if pa.types.is_integer(pa_type):
                    ogr_type = ogr.OFTInteger64 if pa.types.is_int64(pa_type) else ogr.OFTInteger
                elif pa.types.is_floating(pa_type):
                    ogr_type = ogr.OFTReal
                elif pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type):
                    ogr_type = ogr.OFTString
                elif pa.types.is_binary(pa_type) or pa.types.is_large_binary(pa_type):
                    ogr_type = ogr.OFTBinary
                elif pa.types.is_boolean(pa_type):
                    ogr_type = ogr.OFTInteger
                elif pa.types.is_date(pa_type):
                    ogr_type = ogr.OFTDate
                elif pa.types.is_timestamp(pa_type):
                    ogr_type = ogr.OFTDateTime
                else:
                    ogr_type = ogr.OFTString

                field_defn = ogr.FieldDefn(field_name, ogr_type)
                if ogr_type == ogr.OFTString:
                    field_defn.SetWidth(254)

                if layer.CreateField(field_defn) != 0:
                    self.log(f"Warning: Failed to create field: {field_name}", "WARNING")
                else:
                    field_mapping[field_name] = layer.GetLayerDefn().GetFieldIndex(field_name)

            self.log(f"Created {len(field_mapping)} attribute fields", "SUCCESS")
            self.log("", "INFO")
            self.log("Starting data conversion...", "INFO")
            self.log("-" * 80, "INFO")

            processed = 0
            batch_num = 0
            last_log_count = 0
            last_log_time = time.time()

            for row_group_idx in range(pf.metadata.num_row_groups):
                if self.stop_flag:
                    break

                batch_num += 1
                table = pf.read_row_group(row_group_idx)
                df = table.to_pandas()
                batch_size = len(df)

                self.log(
                    f"Processing row group {batch_num}/{pf.metadata.num_row_groups}: "
                    f"{batch_size:,} rows",
                    "INFO"
                )

                if x_field not in df.columns or y_field not in df.columns:
                    raise Exception(f"Coordinate fields not found: X={x_field}, Y={y_field}")

                x_values = df[x_field].values
                y_values = df[y_field].values

                layer.StartTransaction()

                for idx in range(len(df)):
                    if self.stop_flag:
                        break

                    x = x_values[idx]
                    y = y_values[idx]

                    if (x is None or y is None
                            or (isinstance(x, float) and np.isnan(x))
                            or (isinstance(y, float) and np.isnan(y))):
                        processed += 1
                        continue

                    point = ogr.Geometry(ogr.wkbPoint)
                    point.AddPoint(float(x), float(y))

                    feature = ogr.Feature(layer.GetLayerDefn())
                    feature.SetGeometry(point)

                    for field_name, field_idx in field_mapping.items():
                        if field_name in df.columns:
                            val = df.iloc[idx][field_name]
                            if val is None or (isinstance(val, float) and np.isnan(val)):
                                feature.SetFieldNull(field_idx)
                            else:
                                try:
                                    feature.SetField(field_idx, val)
                                except Exception:
                                    feature.SetField(field_idx, str(val))

                    if layer.CreateFeature(feature) != 0:
                        self.log(
                            f"Warning: Failed to create feature at index {processed}",
                            "WARNING"
                        )

                    feature = None
                    processed += 1

                    if processed - last_log_count >= log_interval:
                        self.speed_tracker.update(processed - last_log_count)
                        now = time.time()
                        interval_time = now - last_log_time
                        interval_speed = (
                            (processed - last_log_count) / interval_time if interval_time > 0 else 0
                        )
                        avg_speed = self.speed_tracker.get_avg_speed()
                        pct = processed / total_rows * 100 if total_rows > 0 else 0
                        remaining = total_rows - processed
                        eta = remaining / avg_speed if avg_speed > 0 else 0
                        elapsed = now - self.speed_tracker.start_time

                        self.log(
                            f"Row {processed:>12,}/{total_rows:,} ({pct:>5.1f}%) | "
                            f"Speed: {interval_speed:>8,.0f}/s (avg: {avg_speed:>8,.0f}/s) | "
                            f"Elapsed: {self.format_time(elapsed)} | "
                            f"ETA: {self.format_time(eta)}",
                            "INFO"
                        )
                        self.update_progress(processed, total_rows, f"Row {processed:,}")
                        last_log_count = processed
                        last_log_time = now

                layer.CommitTransaction()
                self.log(f"Row group {batch_num} committed", "SUCCESS")

            ds = None
            elapsed = time.time() - start_time

            self.log("", "SUCCESS")
            self.log("=" * 80, "SUCCESS")
            self.log("Conversion Complete!", "SUCCESS")
            self.log("-" * 80, "SUCCESS")
            self.log(f"Total Features Created : {processed:,}", "INFO")
            self.log(f"Total Time             : {self.format_time(elapsed)}", "INFO")
            if self.speed_tracker:
                self.log(f"Average Speed          : {self.speed_tracker.get_avg_speed():,.0f} rows/sec", "INFO")
            self.log(f"Output GDB             : {gdb_path}", "INFO")
            self.log(f"Layer Name             : {layer_name}", "INFO")
            self.log("=" * 80, "SUCCESS")
            return True

        except Exception as e:
            self.log(f"Conversion failed: {e}", "ERROR")
            self.log(traceback.format_exc(), "ERROR")
            return False

    def stop(self):
        self.stop_flag = True
        self.log("Stopping...", "WARNING")


# ============================================================================
# GUI Application
# ============================================================================

class Application:
    def __init__(self, root):
        self.root = root
        self.converter = None
        self.parquet_converter = None
        self.thread = None
        self.log_queue = queue.Queue()
        self.log_queue_p2g = queue.Queue()

        self._setup_window()
        self._setup_styles()
        self._build_ui()
        self._process_queue()

    def _setup_window(self):
        self.root.title("GeoParquet Converter")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 750)
        self.root.configure(bg=Theme.BG_MAIN)

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TProgressbar', troughcolor=Theme.PROGRESS_BG, background=Theme.PROGRESS_FG, thickness=8)
        style.configure('TCombobox', fieldbackground='white', background='white')
        style.configure('TNotebook', background=Theme.BG_MAIN)
        style.configure('TNotebook.Tab', font=('Segoe UI', 11, 'bold'), padding=[20, 10])

    def _build_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tab_gdb2parquet = tk.Frame(self.notebook, bg=Theme.BG_MAIN)
        self.notebook.add(self.tab_gdb2parquet, text=f" {Icons.CONVERT} GDB → Parquet ")

        self.tab_parquet2gdb = tk.Frame(self.notebook, bg=Theme.BG_MAIN)
        self.notebook.add(self.tab_parquet2gdb, text=f" {Icons.REVERSE} Parquet → GDB ")

        self._build_gdb2parquet_tab()
        self._build_parquet2gdb_tab()

    # =========================================================================
    # GDB → Parquet tab
    # =========================================================================

    def _build_gdb2parquet_tab(self):
        main_container = tk.Frame(self.tab_gdb2parquet, bg=Theme.BG_MAIN, padx=10, pady=10)
        main_container.pack(fill=tk.BOTH, expand=True)
        main_container.columnconfigure(0, weight=1)
        main_container.columnconfigure(1, weight=2)
        main_container.rowconfigure(0, weight=1)
        self._build_left_panel_g2p(main_container)
        self._build_right_panel_g2p(main_container)

    def _build_left_panel_g2p(self, parent):
        panel = tk.Frame(parent, bg=Theme.BG_CARD, highlightbackground=Theme.BORDER,
                         highlightthickness=1, relief='flat')
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        inner = tk.Frame(panel, bg=Theme.BG_CARD, padx=25, pady=25)
        inner.pack(fill=tk.BOTH, expand=True)

        title_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        title_frame.pack(fill=tk.X, pady=(0, 25))
        tk.Label(title_frame, text=f"{Icons.CONVERT} GDB to Parquet",
                 font=('Segoe UI', 18, 'bold'), bg=Theme.BG_CARD, fg=Theme.PRIMARY).pack(anchor='w')
        tk.Label(title_frame, text="Convert ESRI GDB layers to Apache Parquet format",
                 font=('Segoe UI', 10), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack(anchor='w')

        # Input
        input_frame = tk.LabelFrame(inner, text=f"{Icons.FOLDER} Input Settings",
                                    font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                    fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        input_frame.pack(fill=tk.X, pady=(0, 20))

        tk.Label(input_frame, text="GDB File:", font=('Segoe UI', 10), bg=Theme.BG_CARD).pack(anchor='w', pady=(0, 5))
        gdb_row = tk.Frame(input_frame, bg=Theme.BG_CARD)
        gdb_row.pack(fill=tk.X, pady=(0, 15))
        self.gdb_var = tk.StringVar()
        tk.Entry(gdb_row, textvariable=self.gdb_var, font=('Consolas', 9), width=40).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(gdb_row, text="Browse", command=self._browse_gdb, font=('Segoe UI', 9),
                  bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY, relief='flat', padx=15).pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(input_frame, text="Layer:", font=('Segoe UI', 10), bg=Theme.BG_CARD).pack(anchor='w', pady=(0, 5))
        layer_row = tk.Frame(input_frame, bg=Theme.BG_CARD)
        layer_row.pack(fill=tk.X)
        self.layer_var = tk.StringVar()
        self.layer_combo = ttk.Combobox(layer_row, textvariable=self.layer_var, state='readonly', width=35)
        self.layer_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.layer_combo.bind('<<ComboboxSelected>>', self._on_layer_select)
        tk.Button(layer_row, text="Refresh", command=self._refresh, font=('Segoe UI', 9),
                  bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY, relief='flat', padx=15).pack(side=tk.LEFT, padx=(10, 0))

        self.info_var = tk.StringVar(value="Select a GDB file to begin")
        tk.Label(input_frame, textvariable=self.info_var, font=('Segoe UI', 11, 'bold'),
                 bg=Theme.BG_CARD, fg=Theme.PRIMARY).pack(anchor='w', pady=(15, 0))

        # Output
        output_frame = tk.LabelFrame(inner, text=f"{Icons.SAVE} Output Settings",
                                     font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                     fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        output_frame.pack(fill=tk.X, pady=(0, 20))

        tk.Label(output_frame, text="Output Directory:", font=('Segoe UI', 10), bg=Theme.BG_CARD).pack(anchor='w', pady=(0, 5))
        out_row = tk.Frame(output_frame, bg=Theme.BG_CARD)
        out_row.pack(fill=tk.X, pady=(0, 15))
        self.out_dir_var = tk.StringVar()
        tk.Entry(out_row, textvariable=self.out_dir_var, font=('Consolas', 9), width=40).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(out_row, text="Browse", command=self._browse_out, font=('Segoe UI', 9),
                  bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY, relief='flat', padx=15).pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(output_frame, text="Filename:", font=('Segoe UI', 10), bg=Theme.BG_CARD).pack(anchor='w', pady=(0, 5))
        self.out_name_var = tk.StringVar(value="output.parquet")
        tk.Entry(output_frame, textvariable=self.out_name_var, font=('Consolas', 9), width=40).pack(anchor='w')

        # Parameters
        params_frame = tk.LabelFrame(inner, text=f"{Icons.GEAR} Parameters",
                                     font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                     fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        params_frame.pack(fill=tk.X, pady=(0, 20))

        batch_row = tk.Frame(params_frame, bg=Theme.BG_CARD)
        batch_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(batch_row, text="Batch Size:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=15, anchor='w').pack(side=tk.LEFT)
        self.chunk_var = tk.StringVar(value="1000000")
        tk.Entry(batch_row, textvariable=self.chunk_var, font=('Consolas', 9), width=15).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(batch_row, text="rows", font=('Segoe UI', 9), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack(side=tk.LEFT)

        log_row = tk.Frame(params_frame, bg=Theme.BG_CARD)
        log_row.pack(fill=tk.X)
        tk.Label(log_row, text="Log Interval:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=15, anchor='w').pack(side=tk.LEFT)
        self.log_interval_var = tk.StringVar(value="10000")
        tk.Entry(log_row, textvariable=self.log_interval_var, font=('Consolas', 9), width=15).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(log_row, text="rows", font=('Segoe UI', 9), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack(side=tk.LEFT)

        # Buttons
        btn_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        btn_frame.pack(fill=tk.X, pady=(10, 0))
        self.start_btn = tk.Button(btn_frame, text=f"{Icons.PLAY} START CONVERSION",
                                   command=self._start, font=('Segoe UI', 12, 'bold'),
                                   bg=Theme.SUCCESS, fg='white', relief='flat', padx=25, pady=12, cursor='hand2')
        self.start_btn.pack(side=tk.LEFT, padx=(0, 15))
        self.stop_btn = tk.Button(btn_frame, text=f"{Icons.STOP} STOP",
                                  command=self._stop, font=('Segoe UI', 12, 'bold'),
                                  bg=Theme.ERROR, fg='white', relief='flat', padx=25, pady=12,
                                  state=tk.DISABLED, cursor='hand2')
        self.stop_btn.pack(side=tk.LEFT)

    def _build_right_panel_g2p(self, parent):
        panel = tk.Frame(parent, bg=Theme.BG_CARD, highlightbackground=Theme.BORDER,
                         highlightthickness=1, relief='flat')
        panel.grid(row=0, column=1, sticky="nsew")

        inner = tk.Frame(panel, bg=Theme.BG_CARD, padx=20, pady=20)
        inner.pack(fill=tk.BOTH, expand=True)

        progress_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        progress_frame.pack(fill=tk.X, pady=(0, 15))

        status_row = tk.Frame(progress_frame, bg=Theme.BG_CARD)
        status_row.pack(fill=tk.X, pady=(0, 10))
        self.status_label = tk.Label(status_row, text=f"{Icons.INFO} Ready",
                                     font=('Segoe UI', 14, 'bold'), bg=Theme.BG_CARD, fg=Theme.TEXT_PRIMARY)
        self.status_label.pack(side=tk.LEFT)
        self.timer_label = tk.Label(status_row, text="", font=('Consolas', 12),
                                    bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED)
        self.timer_label.pack(side=tk.RIGHT)

        self.prog_var = tk.DoubleVar()
        self.prog_bar = ttk.Progressbar(progress_frame, variable=self.prog_var, maximum=100,
                                        length=600, mode='determinate')
        self.prog_bar.pack(fill=tk.X, pady=(0, 5))
        self.prog_text = tk.StringVar(value="Waiting for conversion...")
        tk.Label(progress_frame, textvariable=self.prog_text, font=('Consolas', 10),
                 bg=Theme.BG_CARD, fg=Theme.TEXT_SECONDARY).pack(anchor='w')

        stats_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        stats_frame.pack(fill=tk.X, pady=(0, 15))
        self.stat_labels = {}
        for key, label, default in [
            ('current', 'Current Speed', '0/s'), ('average', 'Avg Speed', '0/s'),
            ('elapsed', 'Elapsed', '--'), ('eta', 'ETA', '--')
        ]:
            frame = tk.Frame(stats_frame, bg=Theme.BG_CARD)
            frame.pack(side=tk.LEFT, expand=True, fill=tk.X)
            tk.Label(frame, text=label, font=('Segoe UI', 9), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack()
            self.stat_labels[key] = tk.Label(frame, text=default, font=('Segoe UI', 14, 'bold'),
                                             bg=Theme.BG_CARD, fg=Theme.PRIMARY)
            self.stat_labels[key].pack()

        action_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        action_frame.pack(fill=tk.X, pady=(0, 15))
        tk.Button(action_frame, text=f"{Icons.VIEW} View Parquet", command=self._view_parquet,
                  font=('Segoe UI', 10), bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY,
                  relief='flat', padx=15, pady=8).pack(side=tk.LEFT, padx=(0, 10))
        tk.Button(action_frame, text=f"{Icons.CLEAR} Clear Log", command=self._clear_log,
                  font=('Segoe UI', 10), bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY,
                  relief='flat', padx=15, pady=8).pack(side=tk.LEFT)

        log_frame = tk.Frame(inner, bg=Theme.BG_LOG)
        log_frame.pack(fill=tk.BOTH, expand=True)
        tk.Label(log_frame, text=f" {Icons.DATA} Processing Log", font=('Segoe UI', 10, 'bold'),
                 bg=Theme.BG_DARK, fg=Theme.TEXT_LIGHT, anchor='w', padx=10, pady=8).pack(fill=tk.X)
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, bg=Theme.BG_LOG,
                                                  fg='#e8e8e8', font=('Consolas', 10),
                                                  insertbackground='white', relief='flat', padx=15, pady=10)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        for tag, color, font_extra in [
            ('INFO', '#e8e8e8', None), ('SUCCESS', '#4ade80', None),
            ('WARNING', '#fbbf24', None), ('ERROR', '#f87171', None),
            ('HEADER', '#60a5fa', ('Consolas', 11, 'bold')), ('DETAIL', '#9ca3af', None),
            ('SYSTEM', '#a78bfa', None)
        ]:
            cfg = {'foreground': color}
            if font_extra:
                cfg['font'] = font_extra
            self.log_text.tag_configure(tag, **cfg)

    # =========================================================================
    # Parquet → GDB tab
    # =========================================================================

    def _build_parquet2gdb_tab(self):
        main_container = tk.Frame(self.tab_parquet2gdb, bg=Theme.BG_MAIN, padx=10, pady=10)
        main_container.pack(fill=tk.BOTH, expand=True)
        main_container.columnconfigure(0, weight=1)
        main_container.columnconfigure(1, weight=2)
        main_container.rowconfigure(0, weight=1)
        self._build_left_panel_p2g(main_container)
        self._build_right_panel_p2g(main_container)

    def _build_left_panel_p2g(self, parent):
        panel = tk.Frame(parent, bg=Theme.BG_CARD, highlightbackground=Theme.BORDER,
                         highlightthickness=1, relief='flat')
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        inner = tk.Frame(panel, bg=Theme.BG_CARD, padx=25, pady=25)
        inner.pack(fill=tk.BOTH, expand=True)

        title_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        title_frame.pack(fill=tk.X, pady=(0, 25))
        tk.Label(title_frame, text=f"{Icons.REVERSE} Parquet to GDB",
                 font=('Segoe UI', 18, 'bold'), bg=Theme.BG_CARD, fg=Theme.PRIMARY).pack(anchor='w')
        tk.Label(title_frame, text="Convert Apache Parquet files to ESRI GDB point feature class",
                 font=('Segoe UI', 10), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack(anchor='w')

        # Input
        input_frame = tk.LabelFrame(inner, text=f"{Icons.FILE} Input Parquet",
                                    font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                    fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        input_frame.pack(fill=tk.X, pady=(0, 20))

        tk.Label(input_frame, text="Parquet File:", font=('Segoe UI', 10), bg=Theme.BG_CARD).pack(anchor='w', pady=(0, 5))
        parquet_row = tk.Frame(input_frame, bg=Theme.BG_CARD)
        parquet_row.pack(fill=tk.X, pady=(0, 15))
        self.p2g_parquet_var = tk.StringVar()
        tk.Entry(parquet_row, textvariable=self.p2g_parquet_var, font=('Consolas', 9), width=40).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(parquet_row, text="Browse", command=self._browse_parquet_p2g,
                  font=('Segoe UI', 9), bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY,
                  relief='flat', padx=15).pack(side=tk.LEFT, padx=(10, 0))

        self.p2g_info_var = tk.StringVar(value="Select a Parquet file to begin")
        tk.Label(input_frame, textvariable=self.p2g_info_var, font=('Segoe UI', 11, 'bold'),
                 bg=Theme.BG_CARD, fg=Theme.PRIMARY).pack(anchor='w', pady=(10, 0))

        # Geometry
        geom_frame = tk.LabelFrame(inner, text=f"{Icons.POINT} Geometry Settings",
                                   font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                   fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        geom_frame.pack(fill=tk.X, pady=(0, 20))

        x_row = tk.Frame(geom_frame, bg=Theme.BG_CARD)
        x_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(x_row, text="X (Longitude) Field:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=18, anchor='w').pack(side=tk.LEFT)
        self.p2g_x_var = tk.StringVar()
        self.p2g_x_combo = ttk.Combobox(x_row, textvariable=self.p2g_x_var, state='readonly', width=25)
        self.p2g_x_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

        y_row = tk.Frame(geom_frame, bg=Theme.BG_CARD)
        y_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(y_row, text="Y (Latitude) Field:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=18, anchor='w').pack(side=tk.LEFT)
        self.p2g_y_var = tk.StringVar()
        self.p2g_y_combo = ttk.Combobox(y_row, textvariable=self.p2g_y_var, state='readonly', width=25)
        self.p2g_y_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

        epsg_row = tk.Frame(geom_frame, bg=Theme.BG_CARD)
        epsg_row.pack(fill=tk.X)
        tk.Label(epsg_row, text="Spatial Reference:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=18, anchor='w').pack(side=tk.LEFT)
        self.projections = {
            "4087 - WGS84 World Equidistant Cylindrical": "4087",
            "4326 - WGS84 Geographic": "4326",
            "3857 - Web Mercator": "3857",
            "32650 - WGS84 UTM Zone 50N": "32650",
            "32651 - WGS84 UTM Zone 51N": "32651",
            "4490 - CGCS2000": "4490",
            "4549 - CGCS2000 3-degree GK Zone 39": "4549",
            "Custom...": "custom"
        }
        self.p2g_proj_var = tk.StringVar(value="4087 - WGS84 World Equidistant Cylindrical")
        self.p2g_proj_combo = ttk.Combobox(epsg_row, textvariable=self.p2g_proj_var,
                                           values=list(self.projections.keys()),
                                           state='readonly', width=38)
        self.p2g_proj_combo.pack(side=tk.LEFT)
        self.p2g_proj_combo.bind('<<ComboboxSelected>>', self._on_projection_select)

        self.p2g_custom_epsg_frame = tk.Frame(geom_frame, bg=Theme.BG_CARD)
        tk.Label(self.p2g_custom_epsg_frame, text="Custom EPSG:", font=('Segoe UI', 10),
                 bg=Theme.BG_CARD, width=18, anchor='w').pack(side=tk.LEFT)
        self.p2g_epsg_var = tk.StringVar(value="4087")
        self.p2g_custom_epsg_entry = tk.Entry(self.p2g_custom_epsg_frame, textvariable=self.p2g_epsg_var,
                                              font=('Consolas', 9), width=10)
        self.p2g_custom_epsg_entry.pack(side=tk.LEFT)
        tk.Label(self.p2g_custom_epsg_frame, text="(Enter EPSG code)", font=('Segoe UI', 9),
                 bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack(side=tk.LEFT, padx=(10, 0))

        # Output GDB
        output_frame = tk.LabelFrame(inner, text=f"{Icons.SAVE} Output GDB Settings",
                                     font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                     fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        output_frame.pack(fill=tk.X, pady=(0, 20))

        tk.Label(output_frame, text="Output GDB:", font=('Segoe UI', 10), bg=Theme.BG_CARD).pack(anchor='w', pady=(0, 5))
        gdb_row = tk.Frame(output_frame, bg=Theme.BG_CARD)
        gdb_row.pack(fill=tk.X, pady=(0, 15))
        self.p2g_gdb_var = tk.StringVar()
        tk.Entry(gdb_row, textvariable=self.p2g_gdb_var, font=('Consolas', 9), width=40).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(gdb_row, text="Browse", command=self._browse_gdb_p2g,
                  font=('Segoe UI', 9), bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY,
                  relief='flat', padx=15).pack(side=tk.LEFT, padx=(10, 0))

        layer_row = tk.Frame(output_frame, bg=Theme.BG_CARD)
        layer_row.pack(fill=tk.X)
        tk.Label(layer_row, text="Layer Name:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=12, anchor='w').pack(side=tk.LEFT)
        self.p2g_layer_var = tk.StringVar(value="points")
        tk.Entry(layer_row, textvariable=self.p2g_layer_var, font=('Consolas', 9), width=30).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Parameters
        params_frame = tk.LabelFrame(inner, text=f"{Icons.GEAR} Parameters",
                                     font=('Segoe UI', 11, 'bold'), bg=Theme.BG_CARD,
                                     fg=Theme.TEXT_PRIMARY, padx=15, pady=15)
        params_frame.pack(fill=tk.X, pady=(0, 20))
        log_row = tk.Frame(params_frame, bg=Theme.BG_CARD)
        log_row.pack(fill=tk.X)
        tk.Label(log_row, text="Log Interval:", font=('Segoe UI', 10), bg=Theme.BG_CARD,
                 width=15, anchor='w').pack(side=tk.LEFT)
        self.p2g_log_interval_var = tk.StringVar(value="10000")
        tk.Entry(log_row, textvariable=self.p2g_log_interval_var, font=('Consolas', 9), width=15).pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(log_row, text="rows", font=('Segoe UI', 9), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack(side=tk.LEFT)

        # Buttons
        btn_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        btn_frame.pack(fill=tk.X, pady=(10, 0))
        self.p2g_start_btn = tk.Button(btn_frame, text=f"{Icons.PLAY} START CONVERSION",
                                       command=self._start_p2g, font=('Segoe UI', 12, 'bold'),
                                       bg=Theme.SUCCESS, fg='white', relief='flat', padx=25, pady=12, cursor='hand2')
        self.p2g_start_btn.pack(side=tk.LEFT, padx=(0, 15))
        self.p2g_stop_btn = tk.Button(btn_frame, text=f"{Icons.STOP} STOP",
                                      command=self._stop_p2g, font=('Segoe UI', 12, 'bold'),
                                      bg=Theme.ERROR, fg='white', relief='flat', padx=25, pady=12,
                                      state=tk.DISABLED, cursor='hand2')
        self.p2g_stop_btn.pack(side=tk.LEFT)

    def _build_right_panel_p2g(self, parent):
        panel = tk.Frame(parent, bg=Theme.BG_CARD, highlightbackground=Theme.BORDER,
                         highlightthickness=1, relief='flat')
        panel.grid(row=0, column=1, sticky="nsew")

        inner = tk.Frame(panel, bg=Theme.BG_CARD, padx=20, pady=20)
        inner.pack(fill=tk.BOTH, expand=True)

        progress_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        progress_frame.pack(fill=tk.X, pady=(0, 15))

        status_row = tk.Frame(progress_frame, bg=Theme.BG_CARD)
        status_row.pack(fill=tk.X, pady=(0, 10))
        self.p2g_status_label = tk.Label(status_row, text=f"{Icons.INFO} Ready",
                                         font=('Segoe UI', 14, 'bold'), bg=Theme.BG_CARD, fg=Theme.TEXT_PRIMARY)
        self.p2g_status_label.pack(side=tk.LEFT)
        self.p2g_timer_label = tk.Label(status_row, text="", font=('Consolas', 12),
                                        bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED)
        self.p2g_timer_label.pack(side=tk.RIGHT)

        self.p2g_prog_var = tk.DoubleVar()
        self.p2g_prog_bar = ttk.Progressbar(progress_frame, variable=self.p2g_prog_var, maximum=100,
                                            length=600, mode='determinate')
        self.p2g_prog_bar.pack(fill=tk.X, pady=(0, 5))
        self.p2g_prog_text = tk.StringVar(value="Waiting for conversion...")
        tk.Label(progress_frame, textvariable=self.p2g_prog_text, font=('Consolas', 10),
                 bg=Theme.BG_CARD, fg=Theme.TEXT_SECONDARY).pack(anchor='w')

        stats_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        stats_frame.pack(fill=tk.X, pady=(0, 15))
        self.p2g_stat_labels = {}
        for key, label, default in [
            ('current', 'Current Speed', '0/s'), ('average', 'Avg Speed', '0/s'),
            ('elapsed', 'Elapsed', '--'), ('eta', 'ETA', '--')
        ]:
            frame = tk.Frame(stats_frame, bg=Theme.BG_CARD)
            frame.pack(side=tk.LEFT, expand=True, fill=tk.X)
            tk.Label(frame, text=label, font=('Segoe UI', 9), bg=Theme.BG_CARD, fg=Theme.TEXT_MUTED).pack()
            self.p2g_stat_labels[key] = tk.Label(frame, text=default, font=('Segoe UI', 14, 'bold'),
                                                 bg=Theme.BG_CARD, fg=Theme.PRIMARY)
            self.p2g_stat_labels[key].pack()

        action_frame = tk.Frame(inner, bg=Theme.BG_CARD)
        action_frame.pack(fill=tk.X, pady=(0, 15))
        tk.Button(action_frame, text=f"{Icons.VIEW} View Parquet", command=self._view_parquet_p2g,
                  font=('Segoe UI', 10), bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY,
                  relief='flat', padx=15, pady=8).pack(side=tk.LEFT, padx=(0, 10))
        tk.Button(action_frame, text=f"{Icons.CLEAR} Clear Log", command=self._clear_log_p2g,
                  font=('Segoe UI', 10), bg=Theme.PRIMARY_LIGHT, fg=Theme.PRIMARY,
                  relief='flat', padx=15, pady=8).pack(side=tk.LEFT)

        log_frame = tk.Frame(inner, bg=Theme.BG_LOG)
        log_frame.pack(fill=tk.BOTH, expand=True)
        tk.Label(log_frame, text=f" {Icons.DATA} Processing Log", font=('Segoe UI', 10, 'bold'),
                 bg=Theme.BG_DARK, fg=Theme.TEXT_LIGHT, anchor='w', padx=10, pady=8).pack(fill=tk.X)
        self.p2g_log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, bg=Theme.BG_LOG,
                                                      fg='#e8e8e8', font=('Consolas', 10),
                                                      insertbackground='white', relief='flat', padx=15, pady=10)
        self.p2g_log_text.pack(fill=tk.BOTH, expand=True)

        for tag, color, font_extra in [
            ('INFO', '#e8e8e8', None), ('SUCCESS', '#4ade80', None),
            ('WARNING', '#fbbf24', None), ('ERROR', '#f87171', None),
            ('HEADER', '#60a5fa', ('Consolas', 11, 'bold')), ('DETAIL', '#9ca3af', None),
            ('SYSTEM', '#a78bfa', None)
        ]:
            cfg = {'foreground': color}
            if font_extra:
                cfg['font'] = font_extra
            self.p2g_log_text.tag_configure(tag, **cfg)

    # =========================================================================
    # GDB → Parquet event handlers
    # =========================================================================

    def _browse_gdb(self):
        path = filedialog.askdirectory(title="Select GDB Folder")
        if path:
            self.gdb_var.set(path)
            self._refresh()

    def _browse_out(self):
        path = filedialog.askdirectory(title="Select Output Directory")
        if path:
            self.out_dir_var.set(path)

    def _refresh(self):
        gdb = self.gdb_var.get()
        if not gdb:
            return
        try:
            conv = GDBConverter()
            layers = conv.get_layers(gdb)
            self.layer_combo['values'] = layers
            if layers:
                self.layer_combo.current(0)
                self._on_layer_select()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _on_layer_select(self, event=None):
        gdb = self.gdb_var.get()
        layer = self.layer_var.get()
        if not gdb or not layer:
            return
        try:
            conv = GDBConverter()
            info = conv.get_layer_info(gdb, layer)
            self.info_var.set(
                f"{Icons.CHART} {info['field_count']} fields | {Icons.DATA} {info['feature_count']:,} rows"
            )
            self.out_name_var.set(f"{layer}.parquet")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _start(self):
        gdb = self.gdb_var.get()
        layer = self.layer_var.get()
        out_dir = self.out_dir_var.get()
        out_name = self.out_name_var.get()

        if not all([gdb, layer, out_dir, out_name]):
            messagebox.showwarning("Warning", "Please fill in all required fields")
            return

        try:
            chunk = int(self.chunk_var.get())
            log_interval = int(self.log_interval_var.get())
        except Exception:
            messagebox.showerror("Error", "Parameters must be numeric")
            return

        output = os.path.join(out_dir, out_name)
        if os.path.exists(output):
            if not messagebox.askyesno("Confirm", f"File already exists:\n{output}\n\nOverwrite?"):
                return

        self.log_text.delete(1.0, tk.END)
        self.prog_var.set(0)
        self.prog_text.set("Initializing...")
        self.status_label.config(text=f"{Icons.ROCKET} Processing...", fg=Theme.PRIMARY)
        for k in ('current', 'average', 'elapsed', 'eta'):
            self.stat_labels[k].config(text="--")

        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')

        self.thread = threading.Thread(
            target=self._run, args=(gdb, layer, output, chunk, log_interval), daemon=True
        )
        self.thread.start()

    def _run(self, gdb, layer, output, chunk, log_interval):
        try:
            self.converter = GDBConverter(
                log_callback=lambda m, l: self.log_queue.put(("LOG", (m, l))),
                progress_callback=lambda *args: self.log_queue.put(("PROG", args))
            )
            ok = self.converter.convert(gdb, layer, output, chunk, log_interval)
            self.log_queue.put(("DONE" if ok else "FAIL",
                                "Conversion successful!" if ok else "Conversion failed"))
        except Exception as e:
            self.log_queue.put(("FAIL", f"{e}\n{traceback.format_exc()}"))
        finally:
            self.log_queue.put(("FINISH", None))

    def _stop(self):
        if messagebox.askyesno("Confirm", "Stop conversion?"):
            if self.converter:
                self.converter.stop()

    def _view_parquet(self):
        path = filedialog.askopenfilename(filetypes=[("Parquet", "*.parquet")])
        if path:
            self.log_text.delete(1.0, tk.END)
            conv = GDBConverter(log_callback=lambda m, l: self.log_queue.put(("LOG", (m, l))))
            conv._summarize_parquet(path)

    def _clear_log(self):
        self.log_text.delete(1.0, tk.END)

    # =========================================================================
    # Parquet → GDB event handlers
    # =========================================================================

    def _browse_parquet_p2g(self):
        path = filedialog.askopenfilename(
            title="Select Parquet File",
            filetypes=[("Parquet Files", "*.parquet"), ("All Files", "*.*")]
        )
        if path:
            self.p2g_parquet_var.set(path)
            self._refresh_parquet_p2g()

    def _on_projection_select(self, event=None):
        selected = self.p2g_proj_var.get()
        epsg_code = self.projections.get(selected, "4087")
        if epsg_code == "custom":
            self.p2g_custom_epsg_frame.pack(fill=tk.X, pady=(10, 0))
            self.p2g_epsg_var.set("")
        else:
            self.p2g_custom_epsg_frame.pack_forget()
            self.p2g_epsg_var.set(epsg_code)

    def _refresh_parquet_p2g(self):
        parquet_path = self.p2g_parquet_var.get()
        if not parquet_path:
            return
        try:
            conv = ParquetToGDBConverter()
            info = conv.get_parquet_info(parquet_path)
            columns = conv.get_parquet_columns(parquet_path)
            self.p2g_info_var.set(
                f"{Icons.CHART} {info['field_count']} fields | {Icons.DATA} {info['row_count']:,} rows"
            )
            self.p2g_x_combo['values'] = columns
            self.p2g_y_combo['values'] = columns

            x_candidates = ['x', 'X', 'lon', 'Lon', 'LON', 'longitude', 'Longitude', 'LONGITUDE', 'lng']
            y_candidates = ['y', 'Y', 'lat', 'Lat', 'LAT', 'latitude', 'Latitude', 'LATITUDE']
            for col in columns:
                if col in x_candidates:
                    self.p2g_x_var.set(col)
                    break
            for col in columns:
                if col in y_candidates:
                    self.p2g_y_var.set(col)
                    break

            base_name = os.path.splitext(os.path.basename(parquet_path))[0]
            self.p2g_layer_var.set(base_name)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _browse_gdb_p2g(self):
        path = filedialog.askdirectory(title="Select or Create GDB Folder")
        if path:
            if not path.lower().endswith('.gdb'):
                path = path + '.gdb'
            self.p2g_gdb_var.set(path)

    def _start_p2g(self):
        parquet_path = self.p2g_parquet_var.get()
        gdb_path = self.p2g_gdb_var.get()
        layer_name = self.p2g_layer_var.get()
        x_field = self.p2g_x_var.get()
        y_field = self.p2g_y_var.get()
        epsg_code = self.p2g_epsg_var.get()

        if not all([parquet_path, gdb_path, layer_name, x_field, y_field, epsg_code]):
            messagebox.showwarning("Warning", "Please fill in all required fields")
            return

        try:
            epsg = int(epsg_code)
            log_interval = int(self.p2g_log_interval_var.get())
        except Exception:
            messagebox.showerror("Error", "EPSG code and log interval must be numeric")
            return

        if os.path.exists(gdb_path):
            if not messagebox.askyesno("Confirm",
                f"GDB already exists:\n{gdb_path}\n\n"
                f"Layer '{layer_name}' will be replaced if it exists.\nContinue?"):
                return

        self.p2g_log_text.delete(1.0, tk.END)
        self.p2g_prog_var.set(0)
        self.p2g_prog_text.set("Initializing...")
        self.p2g_status_label.config(text=f"{Icons.ROCKET} Processing...", fg=Theme.PRIMARY)
        for k in ('current', 'average', 'elapsed', 'eta'):
            self.p2g_stat_labels[k].config(text="--")

        self.p2g_start_btn.config(state='disabled')
        self.p2g_stop_btn.config(state='normal')

        self.thread = threading.Thread(
            target=self._run_p2g,
            args=(parquet_path, gdb_path, layer_name, x_field, y_field, epsg, log_interval),
            daemon=True
        )
        self.thread.start()

    def _run_p2g(self, parquet_path, gdb_path, layer_name, x_field, y_field, epsg, log_interval):
        try:
            self.parquet_converter = ParquetToGDBConverter(
                log_callback=lambda m, l: self.log_queue_p2g.put(("LOG", (m, l))),
                progress_callback=lambda *args: self.log_queue_p2g.put(("PROG", args))
            )
            ok = self.parquet_converter.convert(
                parquet_path, gdb_path, layer_name, x_field, y_field, epsg,
                log_interval=log_interval
            )
            self.log_queue_p2g.put(("DONE" if ok else "FAIL",
                                    "Conversion successful!" if ok else "Conversion failed"))
        except Exception as e:
            self.log_queue_p2g.put(("FAIL", f"{e}\n{traceback.format_exc()}"))
        finally:
            self.log_queue_p2g.put(("FINISH", None))

    def _stop_p2g(self):
        if messagebox.askyesno("Confirm", "Stop conversion?"):
            if self.parquet_converter:
                self.parquet_converter.stop()

    def _view_parquet_p2g(self):
        path = filedialog.askopenfilename(filetypes=[("Parquet", "*.parquet")])
        if path:
            self.p2g_log_text.delete(1.0, tk.END)
            conv = GDBConverter(log_callback=lambda m, l: self.log_queue_p2g.put(("LOG", (m, l))))
            conv._summarize_parquet(path)

    def _clear_log_p2g(self):
        self.p2g_log_text.delete(1.0, tk.END)

    # =========================================================================
    # Queue processor
    # =========================================================================

    def _format_time(self, s):
        if s < 0:
            return "--"
        h, m, sec = int(s // 3600), int((s % 3600) // 60), int(s % 60)
        if h > 0:
            return f"{h}h {m}m {sec}s"
        elif m > 0:
            return f"{m}m {sec}s"
        return f"{sec}s"

    def _process_queue(self):
        self._drain_queue(self.log_queue, self.log_text, self.prog_var, self.prog_text,
                          self.stat_labels, self.timer_label, self.status_label,
                          self._reset_buttons)
        self._drain_queue(self.log_queue_p2g, self.p2g_log_text, self.p2g_prog_var,
                          self.p2g_prog_text, self.p2g_stat_labels, self.p2g_timer_label,
                          self.p2g_status_label, self._reset_buttons_p2g)
        self.root.after(30, self._process_queue)

    def _drain_queue(self, q, log_widget, prog_var, prog_text, stat_labels,
                     timer_label, status_label, reset_fn):
        try:
            while True:
                item = q.get_nowait()
                typ = item[0]
                if typ == "LOG":
                    msg, level = item[1]
                    log_widget.insert('end', msg + "\n", level)
                    log_widget.see('end')
                elif typ == "PROG":
                    pct, cur, tot, speed, avg_speed, eta, elapsed, _ = item[1]
                    prog_var.set(pct)
                    prog_text.set(f"{cur:,} / {tot:,} ({pct:.1f}%)")
                    stat_labels['current'].config(text=f"{speed:,.0f}/s")
                    stat_labels['average'].config(text=f"{avg_speed:,.0f}/s")
                    stat_labels['elapsed'].config(text=self._format_time(elapsed))
                    stat_labels['eta'].config(text=self._format_time(eta))
                    timer_label.config(text=self._format_time(elapsed))
                elif typ == "DONE":
                    status_label.config(text=f"{Icons.SUCCESS} Complete", fg=Theme.SUCCESS)
                    messagebox.showinfo("Success", item[1])
                    reset_fn()
                elif typ == "FAIL":
                    status_label.config(text=f"{Icons.ERROR} Failed", fg=Theme.ERROR)
                    messagebox.showerror("Failed", item[1])
                    reset_fn()
                elif typ == "FINISH":
                    reset_fn()
        except queue.Empty:
            pass

    def _reset_buttons(self):
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')

    def _reset_buttons_p2g(self):
        self.p2g_start_btn.config(state='normal')
        self.p2g_stop_btn.config(state='disabled')


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    root = tk.Tk()
    app = Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()