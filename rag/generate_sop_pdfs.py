#!/usr/bin/env python3
"""Generate 5 technical CDU & GPU liquid-cooling SOP PDFs for Sirkulyr Phase 3 RAG.

Usage:
    python rag/generate_sop_pdfs.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SOP_DIR = Path(__file__).resolve().parent / "sop_docs"


@dataclass(frozen=True)
class SopSection:
    code: str
    heading: str
    paragraphs: list[str]
    page_break_after: bool = False


@dataclass(frozen=True)
class SopDocument:
    sop_id: str
    filename: str
    title: str
    revision: str
    applies_to: str
    sections: list[SopSection]


SOP_CATALOG: list[SopDocument] = [
    SopDocument(
        sop_id="SOP-CDU-001",
        filename="SOP-CDU-001_Thermal_Throttling_Mitigation.pdf",
        title="GPU Rack Thermal Throttling & High Junction Temperature Mitigation",
        revision="Rev 2.4",
        applies_to="CDU-250kW-LC / NVIDIA GB200 NVL72, HGX B200, HGX H100",
        sections=[
            SopSection(
                code="1.1",
                heading="Trigger Criteria and Severity Classification",
                paragraphs=[
                    "SOP-CDU-001 governs thermal-throttling prevention and active thermal excursion response across liquid-cooled AI GPU racks.",
                    "Advisory Tier triggers when XGBoost 15-minute throttle probability reaches or exceeds 0.536 (cost-optimal validation threshold) OR gpu_temp_max_c enters 80.0 C to 82.9 C with positive gpu_temp_slope_5m (> 0.25 C/min).",
                    "Warning Tier triggers when gpu_temp_max_c reaches 83.0 C to 84.9 C. Critical Tier triggers at gpu_temp_max_c >= 85.0 C (active hardware clock throttling) or RULE_GPU_CRITICAL (gpu_temp_max_c >= 90.0 C).",
                ],
            ),
            SopSection(
                code="1.2",
                heading="Immediate GPU Power Capping and Workload Shedding",
                paragraphs=[
                    "Step 1 (Within 60 seconds): Apply dynamic GPU power cap to 85% of rated rack TDP using cluster power manager (nvidia-smi -pl or Slurm power-cap profile) for Warning Tier, or 70% TDP for Critical Tier.",
                    "Step 2: Pause new job placement on the affected rack (scontrol update NodeName=<rack> State=DRAIN) and checkpoint or migrate preemptible batch training jobs to a standby rack with gpu_temp_max_c < 72.0 C.",
                    "Step 3: If gpu_temp_max_c >= 90.0 C (RULE_GPU_CRITICAL) for 2 consecutive minutes despite power capping, trigger graceful workload evacuation and isolate compute nodes before junction reaches 95.0 C thermal trip.",
                ],
                page_break_after=True,
            ),
            SopSection(
                code="1.3",
                heading="CDU Secondary Loop Pump and Valve Boost",
                paragraphs=[
                    "Verify that no leak alarm or pressure drop exists (inlet_pressure_kpa >= 210 kPa and leak_sensor = FALSE) before boosting secondary pump speed.",
                    "Command CDU secondary pump VFD speed increase by +15% RPM up to the 3,500 RPM rated ceiling to raise flow_lpm and reduce delta_t_c across cold plates.",
                    "Command primary chilled-water control valve to 100% open to bring supply_temp_c toward 31.0 C - 32.5 C, strictly enforcing the anti-condensation floor of ambient_dew_point_c + 2.0 C.",
                ],
            ),
            SopSection(
                code="1.4",
                heading="Verification and Escalation Criteria",
                paragraphs=[
                    "Confirm mitigation effectiveness within 5 minutes: gpu_temp_slope_5m must turn negative (<= -0.30 C/min) and gpu_temp_max_c must drop below 82.0 C within 10 minutes.",
                    "Restore 100% TDP power cap only after gpu_temp_max_c remains below 76.0 C for 15 consecutive minutes and XGBoost throttle probability falls below 0.25.",
                    "Escalate to Facilities NOC under SOP-CDU-005 if supply_temp_c exceeds 35.0 C, or inspect cold-plate fouling under SOP-CDU-004 if thermal_resistance exceeds baseline by > 25%.",
                ],
            ),
        ],
    ),
    SopDocument(
        sop_id="SOP-CDU-002",
        filename="SOP-CDU-002_Coolant_Leak_Emergency_Response.pdf",
        title="Coolant Leak Detection, Hydraulic Isolation & Emergency Shutdown",
        revision="Rev 3.1",
        applies_to="CDU-250kW-LC Secondary PG25 Glycol Manifold & Rack UQD Loops",
        sections=[
            SopSection(
                code="2.1",
                heading="Multi-Signal Leak Confirmation Rules",
                paragraphs=[
                    "SOP-CDU-002 governs any suspected or confirmed PG25 (25% propylene glycol) coolant leak inside the GPU rack manifold or CDU cabinet.",
                    "Physical rope/drip-tray sensors (leak_sensor = TRUE, RULE_LEAK_SENSOR) miss approximately 15% to 25% of localized micro-weeps depending on drip path.",
                    "Therefore, operators MUST treat inlet_pressure_kpa < 200.0 kPa (RULE_LOW_PRESSURE) combined with negative inlet_pressure_slope_5m (< -1.5 kPa/min) or flow_drop_pct_60m > 12% as a confirmed hydraulic breach even when leak_sensor reads FALSE.",
                ],
            ),
            SopSection(
                code="2.2",
                heading="Manifold Isolation and Prohibition on Pump Boost",
                paragraphs=[
                    "CRITICAL SAFETY PROHIBITION: NEVER increase CDU pump RPM when a leak or low inlet pressure (< 200 kPa) is detected; raising loop pressure accelerates glycol spray onto 48V/400V power shelves and PCIe/NVLink backplanes.",
                    "Immediately actuate rack manifold motorized isolation valves MV-IN and MV-OUT to isolate the leaking rack loop from the shared CDU header.",
                    "Reduce CDU pump setpoint to minimum safe circulation or trip the dedicated rack pump once isolation valves confirm closed status.",
                ],
                page_break_after=True,
            ),
            SopSection(
                code="2.3",
                heading="Electrical Cutout and Workload Evacuation",
                paragraphs=[
                    "Major Leak (leak_sensor = TRUE WITH inlet_pressure_kpa < 195 kPa, OR inlet_pressure_kpa < 175 kPa regardless of sensor): Issue immediate SIGTERM checkpoint signal and trip rack PDU breaker / EPO within 30 seconds.",
                    "Minor Micro-Weep (inlet_pressure_kpa between 175 kPa and 200 kPa with leak_sensor = FALSE and gpu_temp_max_c < 83 C): Cordon 3-meter floor perimeter, drain active compute jobs within 3 minutes, power down nodes cleanly, then de-energize rack PDU.",
                ],
            ),
            SopSection(
                code="2.4",
                heading="Spill Containment, Deionized Rinse, and Recommissioning",
                paragraphs=[
                    "Deploy glycol absorbent pads in drip pan and inspect Universal Quick-Disconnects (UQD), manifold O-rings, and braided EPDM hoses using UV tracer dye.",
                    "If PG25 contacted cold-plate exterior or busbar insulation, rinse exclusively with electronics-grade deionized water and vacuum-dry to > 100 MOhm insulation resistance.",
                    "Perform hydrostatic pressure hold test at 300 kPa for 30 minutes with < 0.5 kPa drop before refilling with inhibited PG25 and returning rack to service.",
                ],
            ),
        ],
    ),
    SopDocument(
        sop_id="SOP-CDU-003",
        filename="SOP-CDU-003_Pump_Degradation_Cavitation_Failover.pdf",
        title="CDU Pump Degradation, Bearing Wear & N+1 Redundant Failover",
        revision="Rev 2.2",
        applies_to="CDU-250kW-LC Dual N+1 Magnetic-Drive / Centrifugal Pumps",
        sections=[
            SopSection(
                code="3.1",
                heading="Diagnosing Mechanical Pump Wear vs Cavitation",
                paragraphs=[
                    "SOP-CDU-003 addresses progressive mechanical pump degradation, impeller wear, and suction cavitation detected by CUSUM, LSTM Autoencoder, or vibration thresholds.",
                    "Bearing or impeller wear signature: pump_vibration_mm_s rises steadily above 2.8 mm/s (hard rule RULE_HIGH_VIBRATION fires above 4.0 mm/s), pump_power_per_rpm increases above 0.90 W/RPM, and flow_lpm per RPM drops by 15% to 45% while inlet_pressure_kpa stays near nominal (~245-252 kPa).",
                    "Suction cavitation signature: high short-term flow jitter (flow_std_15m > 3.0 L/min) paired with depressed suction pressure and acoustic crackling at > 3,100 RPM.",
                ],
            ),
            SopSection(
                code="3.2",
                heading="N+1 Standby Pump Hot-Swap Failover Procedure",
                paragraphs=[
                    "Step 1: Pre-check standby pump PUMP-B availability, discharge check-valve readiness, and expansion-tank static pressure (>= 220 kPa).",
                    "Step 2: Start standby PUMP-B and ramp VFD smoothly to 2,500 RPM over 20 seconds in parallel operation while monitoring header pressure (< 285 kPa).",
                    "Step 3: Verify total flow_lpm recovers within +/- 5% of heat-load demand, ramp degraded PUMP-A down to 0 RPM over 15 seconds, close PUMP-A isolation valves, and apply Lockout/Tagout (LOTO).",
                ],
                page_break_after=True,
            ),
            SopSection(
                code="3.3",
                heading="Interim Thermal Protection and Vibration Ceiling",
                paragraphs=[
                    "If standby PUMP-B is unavailable or already in maintenance, cap rack GPU power to 75% TDP immediately under SOP-CDU-001 Section 1.2 so lower flow_lpm maintains gpu_temp_max_c < 82.0 C.",
                    "MANDATORY MECHANICAL LIMIT: Never operate any CDU pump with pump_vibration_mm_s >= 4.5 mm/s RMS for more than 5 minutes; excessive shaft deflection risks catastrophic mechanical seal rupture and glycol leak.",
                    "If cavitation is diagnosed, run the 90-second automatic air-vent purge cycle and inspect the 100-mesh suction Y-strainer differential pressure.",
                ],
            ),
            SopSection(
                code="3.4",
                heading="Overhaul and Return-to-Service Acceptance",
                paragraphs=[
                    "Create CMMS Priority-2 work order attaching 60-minute vibration and pump_power_per_rpm trend.",
                    "Replace bearing cartridge, impeller wear ring, and EPDM shaft seal. Acceptance test requires pump_vibration_mm_s < 1.8 mm/s at 3,000 RPM for 30 minutes before clearing LOTO.",
                ],
            ),
        ],
    ),
    SopDocument(
        sop_id="SOP-CDU-004",
        filename="SOP-CDU-004_Cold_Plate_Fouling_Thermal_Resistance.pdf",
        title="Microchannel Cold-Plate Fouling & High Thermal Resistance Maintenance",
        revision="Rev 1.9",
        applies_to="Direct-to-Chip Copper Microchannel Cold Plates & Rack Manifolds",
        sections=[
            SopSection(
                code="4.1",
                heading="Identifying Cold-Plate Fouling Signature",
                paragraphs=[
                    "SOP-CDU-004 covers thermal degradation caused by particulate clogging, copper-oxide film, or inhibitor precipitation inside 100-micron GPU cold-plate microchannels.",
                    "Diagnostic signature: gpu_temp_max_c climbs toward 83 C - 88 C and thermal_resistance ((gpu_temp_max_c - supply_temp_c) / gpu_power_kw) rises > 25% above rack baseline while supply_temp_c (31-33 C), pump_vibration_mm_s (< 2.2 mm/s), and inlet_pressure_kpa (~250 kPa) remain normal.",
                    "Severe fouling across multiple cold plates may also increase pressure_drop_kpa across the rack manifold or trigger RULE_HIGH_DELTA_T (delta_t_c > 15.0 C) or RULE_HEAT_IMBALANCE.",
                ],
            ),
            SopSection(
                code="4.2",
                heading="Interim Workload Derating and Loop Limits",
                paragraphs=[
                    "Cap affected rack GPU power to 75% - 80% TDP via Slurm/Kubernetes device plugin and prevent high-density 100% utilization collective jobs until cold-plate flushing is scheduled.",
                    "You may raise pump speed moderately (+10% RPM) to improve convective heat transfer, provided manifold pressure_drop_kpa does not exceed 165 kPa and inlet_pressure_kpa stays <= 290 kPa.",
                ],
                page_break_after=True,
            ),
            SopSection(
                code="4.3",
                heading="Coolant Chemistry Audit and Side-Stream Filtration",
                paragraphs=[
                    "Draw 250 mL PG25 sample from CDU sampling port and test: pH must be 8.0 to 9.5, electrical conductivity < 500 uS/cm, reserve alkalinity within OEM spec, and turbidity < 5 NTU.",
                    "Engage CDU 5-micron side-stream polishing filter loop and replace filter cartridge if filter differential pressure exceeds 35 kPa.",
                ],
            ),
            SopSection(
                code="4.4",
                heading="Offline Reverse-Flush Clean-In-Place (CIP) Procedure",
                paragraphs=[
                    "During planned maintenance window, drain compute workloads, power down rack nodes, isolate MV-IN/MV-OUT, and connect portable CIP flush cart.",
                    "Perform bidirectional reverse-flow flush at 1.5x nominal velocity for 45 minutes using pre-filtered inhibited PG25 at 35 C through a 1-micron absolute bag filter.",
                    "Verify post-flush pressure_drop_kpa and thermal_resistance return within 5% of commissioning baseline recorded in gpu_racks metadata.",
                ],
            ),
        ],
    ),
    SopDocument(
        sop_id="SOP-CDU-005",
        filename="SOP-CDU-005_Chiller_Supply_Excursion_Sensor_Faults.pdf",
        title="Facility Chilled-Water Supply Excursion & Telemetry Sensor Fault Triage",
        revision="Rev 2.0",
        applies_to="Primary Facility CHW Interface, Dew-Point Control & CDU Instrumentation",
        sections=[
            SopSection(
                code="5.1",
                heading="Primary Chilled-Water (CHW) Warm Supply Excursion",
                paragraphs=[
                    "SOP-CDU-005 Section 5.1 applies when supply_temp_c rises above 35.0 C while pump_vibration_mm_s (< 2.2 mm/s), inlet_pressure_kpa (~250 kPa), and flow_lpm remain healthy.",
                    "A simultaneous rise in supply_temp_c across racks indicates an upstream facility chiller plant or primary CHW loop disturbance rather than an internal rack CDU failure.",
                    "Action: Command CDU primary CHW valve to 100% open, escalate immediately to Facilities Chiller Plant NOC to verify primary CHW supply temperature, and apply temporary 80% TDP GPU power cap starting with 120 kW GB200 NVL72 racks.",
                ],
            ),
            SopSection(
                code="5.2",
                heading="Dew-Point and Anti-Condensation Interlock",
                paragraphs=[
                    "Under no circumstances may CDU supply_temp_c setpoint be driven below ambient_dew_point_c + 2.0 C (typically >= 20.0 C in Jakarta JKT-DC1/JKT-DC2 halls).",
                    "If ambient humidity rises during an HVAC disturbance, maintain the dew-point safety margin and control gpu_temp_max_c via GPU power capping rather than sub-dew-point coolant.",
                ],
                page_break_after=True,
            ),
            SopSection(
                code="5.3",
                heading="Telemetry Sensor Dropout and Energy-Balance Plausibility",
                paragraphs=[
                    "Single-channel NaN dropouts or 1-sample spikes occur ~0.3% of minutes on ultrasonic flow, pressure, or vibration transducers.",
                    "Cross-check thermodynamic energy balance: Q_coolant = flow_lpm * 0.98 / 60 * 3.9 * (return_temp_c - supply_temp_c) should track approximately 0.80 * gpu_power_kw (within 35% tolerance).",
                    "If one sensor reports NaN or an implausible spike for <= 3 minutes while partner sensors (gpu_temp_max_c, return_temp_c, pump_rpm) remain steady, classify as Instrumentation Fault: hold last-good VFD setpoint, do NOT trip rack power, and create an instrumentation calibration ticket.",
                ],
            ),
            SopSection(
                code="5.4",
                heading="False Leak-Sensor Alarm Verification Protocol",
                paragraphs=[
                    "If leak_sensor flips TRUE for a single sample while inlet_pressure_kpa remains stable (~248-252 kPa, inlet_pressure_slope_5m within +/- 0.3 kPa/min) and flow_drop_pct_60m is < 3%, suspect condensation droplet or rope-sensor false alarm.",
                    "Stage preemptive job checkpointing, keep pump RPM steady (do NOT boost), and dispatch floor technician within 5 minutes to visually inspect drip tray and wipe/reset the rope sensor before initiating an EPO shutdown.",
                    "If leak_sensor persists TRUE for >= 3 consecutive minutes OR inlet_pressure_kpa begins falling (> 3 kPa drop), escalate immediately to SOP-CDU-002 Section 2.2 full isolation.",
                ],
            ),
        ],
    ),
]


def render_sop_pdf(doc: SopDocument, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / doc.filename
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SopTitle",
        parent=styles["Title"],
        fontSize=15,
        leading=19,
        alignment=0,
        spaceAfter=6,
        textColor=colors.HexColor("#0F2942"),
    )
    h2_style = ParagraphStyle(
        "SopSection",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        spaceBefore=10,
        spaceAfter=4,
        textColor=colors.HexColor("#1B4965"),
    )
    body_style = ParagraphStyle(
        "SopBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    pdf = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"{doc.sop_id} - {doc.title}",
        author="Sirkulyr Data Center Operations Engineering",
    )

    story = [
        Paragraph(f"{doc.sop_id}: {doc.title}", title_style),
        Table(
            [
                ["Document ID", doc.sop_id, "Revision", doc.revision],
                ["Applies To", doc.applies_to, "Classification", "AI DC Operations SOP"],
            ],
            colWidths=[28 * mm, 82 * mm, 26 * mm, 38 * mm],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F4F8")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BCCCDC")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            ),
        ),
        Spacer(1, 8),
    ]

    for sec in doc.sections:
        story.append(Paragraph(f"[Section {sec.code}] {sec.heading} ({doc.sop_id})", h2_style))
        for para in sec.paragraphs:
            story.append(Paragraph(para, body_style))
        if sec.page_break_after:
            story.append(PageBreak())

    pdf.build(story)
    return out_path


def generate_all(out_dir: Path = SOP_DIR) -> list[Path]:
    paths = [render_sop_pdf(doc, out_dir) for doc in SOP_CATALOG]
    return paths


if __name__ == "__main__":
    written = generate_all()
    print(f"Generated {len(written)} SOP PDFs in {SOP_DIR}:")
    for p in written:
        print(f" - {p.name} ({p.stat().st_size:,} bytes)")
