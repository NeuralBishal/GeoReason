from datetime import datetime, timezone


# =========================================================
# GEOREASON REPORT SERVICE
# =========================================================

class ReportService:

    @staticmethod
    def build_json_report(analysis_id, analysis):
        """Build a structured JSON report from an analysis session."""

        evidence = analysis["evidence"]
        vlm_caption = analysis.get("vlm_caption")
        history = analysis.get("history", [])

        return {
            "analysis_id": analysis_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": evidence["metadata"],
            "detection": evidence["detection"],
            "spatial_reasoning": evidence["spatial_reasoning"],
            "reliability": evidence["reliability"],
            "summary": evidence["summary"],
            "reliability_summary": evidence["reliability_summary"],
            "vlm_caption": vlm_caption,
            "chat_history": history,
            "limitations": evidence["limitations"],
        }

    @staticmethod
    def build_markdown_report(analysis_id, analysis):
        """Build a human-readable Markdown report from an analysis session."""

        evidence = analysis["evidence"]
        meta = evidence["metadata"]
        detection = evidence["detection"]
        spatial = evidence["spatial_reasoning"]
        reliability = evidence["reliability"]
        vlm_caption = analysis.get("vlm_caption")
        history = analysis.get("history", [])

        lines = [
            "# GeoReason Change Detection Report",
            "",
            f"- **Analysis ID:** `{analysis_id}`",
            f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
            f"- **Location:** {meta.get('geographical_location') or 'Not specified'}",
            f"- **Before Date:** {meta.get('before_date') or 'Not specified'}",
            f"- **After Date:** {meta.get('after_date') or 'Not specified'}",
            "",
        ]

        if meta.get("report_text"):
            lines.extend([
                "## Supplied Temporal Report / Field Notes",
                "",
                meta["report_text"],
                "",
            ])

        lines.extend([
            "## Detection Summary",
            "",
            evidence["summary"],
            "",
            f"- **Algorithm:** {detection['algorithm']}",
            f"- **Changed Area:** {detection['change_percentage']:.2f}% "
            f"({detection['changed_pixels']:,} / {detection['total_pixels']:,} pixels)",
            f"- **Dominant Location:** {spatial.get('dominant_location') or 'Not reported'}",
            f"- **Spatial Decision:** {spatial['decision']}",
            f"- **Review Required:** {'Yes' if reliability['review_required'] else 'No'}",
            "",
            "## Reliability",
            "",
            evidence["reliability_summary"],
            "",
        ])

        if vlm_caption:
            lines.extend(["## VLM Visual Interpretation", ""])
            if vlm_caption.get("success"):
                lines.append(
                    f"**Model:** `{vlm_caption.get('model')}`\n\n"
                    f"{vlm_caption.get('caption')}"
                )
            else:
                lines.append(
                    f"Unavailable: {vlm_caption.get('error', 'Unknown error')}"
                )
            lines.append("")

        if history:
            lines.extend(["## Chat Q&A History", ""])
            for idx, item in enumerate(history, start=1):
                lines.append(f"### Q{idx}: {item.get('question', '')}")
                lines.append("")
                lines.append(item.get("answer", ""))
                lines.append("")

        lines.extend(["## Limitations", ""])
        for item in evidence.get("limitations", []):
            lines.append(f"- {item}")

        return "\n".join(lines) + "\n"
