import base64
import io

from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    PageBreak
)

from utils.image_utils import generate_visualizations


# =========================================================
# GEOREASON PDF REPORT SERVICE
# =========================================================

class ReportService:

    PRIMARY = colors.HexColor("#0F766E")

    DARK = colors.HexColor("#0F172A")

    SECONDARY = colors.HexColor("#475569")

    MUTED = colors.HexColor("#64748B")

    LIGHT = colors.HexColor("#F1F5F9")

    BORDER = colors.HexColor("#CBD5E1")

    WARNING = colors.HexColor("#B45309")

    SUCCESS = colors.HexColor("#047857")

    PAGE_WIDTH, PAGE_HEIGHT = A4

    CONTENT_WIDTH = 164 * mm


    # =====================================================
    # INITIALIZATION
    # =====================================================

    def __init__(self):

        self.styles = self.create_styles()


    # =====================================================
    # REPORT TYPOGRAPHY
    # =====================================================

    def create_styles(self):

        return {

            "title": ParagraphStyle(

                "ReportTitle",

                fontName="Helvetica-Bold",

                fontSize=28,

                leading=34,

                textColor=self.DARK,

                spaceAfter=12

            ),

            "subtitle": ParagraphStyle(

                "ReportSubtitle",

                fontName="Helvetica",

                fontSize=12,

                leading=18,

                textColor=self.SECONDARY,

                spaceAfter=16

            ),

            "heading": ParagraphStyle(

                "SectionHeading",

                fontName="Helvetica-Bold",

                fontSize=16,

                leading=21,

                textColor=self.PRIMARY,

                spaceBefore=10,

                spaceAfter=10

            ),

            "body": ParagraphStyle(

                "ReportBody",

                fontName="Helvetica",

                fontSize=10,

                leading=16,

                textColor=self.DARK,

                spaceAfter=10

            ),

            "small": ParagraphStyle(

                "SmallText",

                fontName="Helvetica",

                fontSize=8,

                leading=12,

                textColor=self.MUTED,

                spaceAfter=6

            ),

            "image_title": ParagraphStyle(

                "ImageTitle",

                fontName="Helvetica-Bold",

                fontSize=10,

                leading=14,

                alignment=TA_CENTER,

                textColor=self.DARK

            ),

            "table_label": ParagraphStyle(

                "TableLabel",

                fontName="Helvetica-Bold",

                fontSize=9,

                leading=13,

                textColor=self.DARK

            ),

            "table_value": ParagraphStyle(

                "TableValue",

                fontName="Helvetica",

                fontSize=9,

                leading=13,

                textColor=self.SECONDARY

            ),

            "warning": ParagraphStyle(

                "WarningText",

                fontName="Helvetica-Bold",

                fontSize=11,

                leading=16,

                textColor=self.WARNING,

                spaceAfter=10

            ),

            "success": ParagraphStyle(

                "SuccessText",

                fontName="Helvetica-Bold",

                fontSize=11,

                leading=16,

                textColor=self.SUCCESS,

                spaceAfter=10

            )

        }


    # =====================================================
    # SAFE TEXT FORMATTING
    # =====================================================

    def paragraph(self, text, style="body"):

        if text is None or text == "":
            text = "Not available"

        safe_text = escape(str(text))

        safe_text = safe_text.replace("\n", "<br/>")

        return Paragraph(

            safe_text,

            self.styles[style]

        )


    # =====================================================
    # PAGE HEADER AND FOOTER
    # =====================================================

    def draw_page(self, canvas, document):

        canvas.saveState()

        width, height = A4

        canvas.setTitle(
            "GeoReason Satellite Change Analysis Report"
        )

        canvas.setAuthor(
            "GeoReason - ACM India Winter School 2026"
        )


        # Header background

        canvas.setFillColor(self.DARK)

        canvas.rect(

            0,

            height - 24 * mm,

            width,

            24 * mm,

            fill=1,

            stroke=0

        )


        # Branding

        canvas.setFont("Helvetica-Bold", 18)

        canvas.setFillColor(colors.white)

        canvas.drawString(

            21 * mm,

            height - 15 * mm,

            "Geo"

        )

        canvas.setFillColor(
            colors.HexColor("#2DD4BF")
        )

        canvas.drawString(

            21 * mm + canvas.stringWidth(
                "Geo",
                "Helvetica-Bold",
                18
            ),

            height - 15 * mm,

            "Reason"

        )


        # Header description

        canvas.setFont("Helvetica", 9)

        canvas.setFillColor(colors.white)

        canvas.drawRightString(

            width - 21 * mm,

            height - 14 * mm,

            "SATELLITE CHANGE ANALYSIS"

        )


        # Accent line

        canvas.setFillColor(
            colors.HexColor("#2DD4BF")
        )

        canvas.rect(

            0,

            height - 25 * mm,

            width,

            1 * mm,

            fill=1,

            stroke=0

        )


        # Footer separator

        canvas.setStrokeColor(self.BORDER)

        canvas.line(

            21 * mm,

            18 * mm,

            width - 21 * mm,

            18 * mm

        )


        # Footer text

        canvas.setFont("Helvetica", 8)

        canvas.setFillColor(self.MUTED)

        canvas.drawString(

            21 * mm,

            11 * mm,

            "ACM India Winter School 2026 | IIIT Allahabad"

        )

        canvas.drawRightString(

            width - 21 * mm,

            11 * mm,

            f"GeoReason | Page {document.page}"

        )

        canvas.restoreState()


    # =====================================================
    # CREATE INFORMATION TABLE
    # =====================================================

    def information_table(self, rows):

        formatted_rows = []

        for label, value in rows:

            formatted_rows.append([

                self.paragraph(
                    label,
                    "table_label"
                ),

                self.paragraph(
                    value,
                    "table_value"
                )

            ])

        table = Table(

            formatted_rows,

            colWidths=[

                65 * mm,

                99 * mm

            ],

            hAlign="CENTER"

        )

        table.setStyle(TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                self.LIGHT
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                self.BORDER
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                9
            ),

            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                9
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7
            )

        ]))

        return table


    # =====================================================
    # CONVERT BASE64 VISUALIZATION TO REPORTLAB IMAGE
    # =====================================================

    @staticmethod
    def decode_image(encoded_image, size=72):

        if not isinstance(encoded_image, str):

            raise ValueError(
                "Expected a Base64 image string."
            )

        if encoded_image.startswith("data:"):

            encoded_image = encoded_image.split(
                ",",
                1
            )[1]

        image_bytes = base64.b64decode(
            encoded_image,
            validate=True
        )

        image_buffer = io.BytesIO(image_bytes)

        return Image(

            image_buffer,

            width=size * mm,

            height=size * mm

        )


    # =====================================================
    # CREATE TWO-IMAGE COMPARISON
    # =====================================================

    def image_pair(

        self,

        left_image,

        right_image,

        left_title,

        right_title

    ):

        rows = [

            [

                self.paragraph(
                    left_title,
                    "image_title"
                ),

                self.paragraph(
                    right_title,
                    "image_title"
                )

            ],

            [

                self.decode_image(left_image),

                self.decode_image(right_image)

            ]

        ]

        table = Table(

            rows,

            colWidths=[82 * mm, 82 * mm],

            hAlign="CENTER"

        )

        table.setStyle(TableStyle([

            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                self.LIGHT
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                6
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                6
            ),

            (
                "BOX",
                (0, 0),
                (-1, -1),
                0.5,
                self.BORDER
            )

        ]))

        return table


    # =====================================================
    # PAGE 1 - EXECUTIVE SUMMARY
    # =====================================================

    def summary_page(self, evidence):

        detection = evidence["detection"]

        metadata = evidence["metadata"]

        spatial = evidence["spatial_reasoning"]

        reliability = evidence["reliability"]

        performance = evidence.get(
            "performance",
            {}
        )

        story = []

        story.append(

            self.paragraph(

                "Satellite Change Analysis",

                "title"

            )

        )

        story.append(

            self.paragraph(

                "Automated geographical change detection "
                "with spatial stability assessment.",

                "subtitle"

            )

        )

        story.append(

            self.paragraph(
                "Analysis information",
                "heading"
            )

        )

        generated_at = datetime.now(
            timezone.utc
        ).strftime("%d %B %Y, %H:%M UTC")

        story.append(

            self.information_table([

                ("Report generated", generated_at),

                (
                    "Geographical location",
                    metadata.get(
                        "geographical_location"
                    ) or "Not provided"
                ),

                (
                    "Earlier observation",
                    metadata.get(
                        "before_date"
                    ) or "Not provided"
                ),

                (
                    "Later observation",
                    metadata.get(
                        "after_date"
                    ) or "Not provided"
                ),

                (
                    "Analysis resolution",
                    "256 x 256 pixels"
                ),

                (
                    "Detection algorithm",
                    detection["algorithm"]
                )

            ])

        )

        story.append(Spacer(1, 5 * mm))

        story.append(

            self.paragraph(
                "Detection statistics",
                "heading"
            )

        )

        inference_ms = performance.get(
            "inference_ms"
        )

        inference_text = (

            f"{inference_ms:.2f} ms"

            if inference_ms is not None

            else "Not available"

        )

        story.append(

            self.information_table([

                (
                    "Predicted change",
                    f"{detection['change_percentage']:.2f}%"
                ),

                (
                    "Predicted unchanged",
                    f"{detection['unchanged_percentage']:.2f}%"
                ),

                (
                    "Changed pixels",
                    f"{detection['changed_pixels']:,}"
                ),

                (
                    "Total pixels",
                    f"{detection['total_pixels']:,}"
                ),

                (
                    "Classification threshold",
                    detection["classification_threshold"]
                ),

                (
                    "Spatial decision",
                    spatial["decision"].replace(
                        "_", " "
                    ).title()
                ),

                (
                    "Detection time",
                    inference_text
                )

            ])

        )

        story.append(Spacer(1, 5 * mm))

        story.append(

            self.paragraph(
                "Executive summary",
                "heading"
            )

        )

        story.append(

            self.paragraph(
                evidence["summary"]
            )

        )

        if reliability["review_required"]:

            story.append(

                self.paragraph(

                    "Human review recommended.",

                    "warning"

                )

            )

        else:

            story.append(

                self.paragraph(

                    "No automatic review criteria were triggered.",

                    "success"

                )

            )

        return story


    # =====================================================
    # PAGE 2 - SATELLITE COMPARISON
    # =====================================================

    def comparison_page(self, images):

        story = []

        story.append(

            self.paragraph(

                "Satellite Image Comparison",

                "title"

            )

        )

        story.append(

            self.paragraph(

                "Earlier and later observations with "
                "the corresponding predicted change mask.",

                "subtitle"

            )

        )

        story.append(

            self.image_pair(

                images["before"],

                images["after"],

                "Before image",

                "After image"

            )

        )

        story.append(Spacer(1, 7 * mm))

        story.append(

            self.image_pair(

                images["mask"],

                images["overlay"],

                "Predicted change mask",

                "Change overlay"

            )

        )

        story.append(Spacer(1, 5 * mm))

        story.append(

            self.paragraph(

                "White mask pixels represent predicted "
                "change. Black pixels represent predicted "
                "unchanged areas. The overlay highlights "
                "detected regions on the satellite image.",

                "small"

            )

        )

        return story


    # =====================================================
    # PAGE 3 - HEATMAP ANALYSIS
    # =====================================================

    def heatmap_page(self, images):

        story = []

        story.append(

            self.paragraph(

                "Change Visualization",

                "title"

            )

        )

        story.append(

            self.paragraph(

                "Pixel-level change scores and stability "
                "under controlled spatial perturbations.",

                "subtitle"

            )

        )

        story.append(

            self.image_pair(

                images["probability_heatmap"],

                images["agreement_heatmap"],

                "Change probability",

                "Prediction agreement"

            )

        )

        story.append(Spacer(1, 4 * mm))

        story.append(

            self.paragraph(

                "The probability heatmap represents model "
                "change scores. The agreement heatmap "
                "represents consistency across spatial "
                "perturbations.",

                "body"

            )

        )

        story.append(

            self.paragraph(

                "Image difference",

                "heading"

            )

        )

        difference = self.decode_image(

            images["difference"],

            size=68

        )

        difference.hAlign = "CENTER"

        story.append(difference)

        story.append(Spacer(1, 4 * mm))

        story.append(

            self.paragraph(

                "Raw visual differences may result from "
                "illumination, shadows, vegetation, seasonal "
                "conditions or structural changes.",

                "small"

            )

        )

        return story


    # =====================================================
    # PAGE 4 - SPATIAL REASONING
    # =====================================================

    def spatial_page(self, evidence):

        spatial = evidence["spatial_reasoning"]

        reliability = evidence["reliability"]

        story = []

        story.append(

            self.paragraph(

                "Spatial Reliability",

                "title"

            )

        )

        story.append(

            self.paragraph(

                "Assessment of dominant change location "
                "under controlled image displacement.",

                "subtitle"

            )

        )

        agreement = spatial.get(
            "agreement_percentage"
        )

        agreement_text = (

            f"{agreement:.2f}%"

            if agreement is not None

            else "Unavailable"

        )

        story.append(

            self.information_table([

                (
                    "Grid configuration",
                    spatial["grid_size"]
                ),

                (
                    "Spatial displacement",
                    f"{spatial['perturbation_pixels']} pixels"
                ),

                (
                    "Total predictions",
                    spatial["total_predictions"]
                ),

                (
                    "Eligible predictions",
                    spatial["valid_predictions"]
                ),

                (
                    "Supporting votes",
                    spatial["supporting_votes"]
                ),

                (
                    "Spatial agreement",
                    agreement_text
                ),

                (
                    "Dominant location",
                    spatial.get(
                        "dominant_location"
                    ) or "Withheld or unavailable"
                ),

                (
                    "Pixel disagreement",
                    (
                        f"{reliability['pixel_disagreement_percentage']:.2f}%"
                    )
                ),

                (
                    "Change area standard deviation",
                    (
                        f"{reliability['change_area_std_pp']:.3f} "
                        "percentage points"
                    )
                ),

                (
                    "Human review",
                    (
                        "Recommended"
                        if reliability["review_required"]
                        else "Not triggered"
                    )
                )

            ])

        )

        story.append(Spacer(1, 6 * mm))

        story.append(

            self.paragraph(
                "Decision explanation",
                "heading"
            )

        )

        story.append(

            self.paragraph(
                reliability["reason"]
            )

        )

        story.append(

            self.paragraph(
                "Spatial voting methodology",
                "heading"
            )

        )

        story.append(

            self.paragraph(

                "The earlier image remains fixed while "
                "the later image is evaluated in its "
                "original position and shifted left, "
                "right, up and down. Each eligible change "
                "mask contributes a dominant grid location."

            )

        )

        story.append(

            self.paragraph(

                "Consistent predictions support a specific "
                "location. Broader agreement may support "
                "a regional description. Insufficient or "
                "widespread evidence can trigger review."

            )

        )

        story.append(

            self.paragraph(

                "Spatial agreement measures prediction "
                "consistency and does not guarantee "
                "geographical correctness.",

                "warning"

            )

        )

        return story


    # =====================================================
    # PAGE 5 - AI INTERPRETATION
    # =====================================================

    def interpretation_page(self, analysis):

        evidence = analysis["evidence"]

        caption = analysis.get("caption")

        story = []

        story.append(

            self.paragraph(

                "AI Interpretation",

                "title"

            )

        )

        story.append(

            self.paragraph(

                "Visual observations, supporting evidence "
                "and analysis limitations.",

                "subtitle"

            )

        )

        if caption:

            story.append(

                self.paragraph(

                    "Visual interpretation",

                    "heading"

                )

            )

            story.append(

                self.paragraph(

                    caption["visual_description"]

                )

            )

            story.append(

                self.paragraph(

                    "Measured change",

                    "heading"

                )

            )

            story.append(

                self.paragraph(

                    caption["measurement"]

                )

            )

            story.append(

                self.paragraph(

                    "Generation information",

                    "heading"

                )

            )

            time_ms = caption.get(
                "response_time_ms"
            )

            time_text = (

                f"{time_ms / 1000:.2f} seconds"

                if time_ms is not None

                else "Unavailable"

            )

            story.append(

                self.information_table([

                    (
                        "Vision model",
                        caption.get("model")
                    ),

                    (
                        "Generation time",
                        time_text
                    ),

                    (
                        "Total tokens",
                        caption.get("total_tokens")
                    ),

                    (
                        "Measurement guard",
                        (
                            "Triggered"
                            if caption.get(
                                "measurement_guard_triggered"
                            )
                            else "Not triggered"
                        )
                    )

                ])

            )

        else:

            story.append(

                self.paragraph(

                    "An AI-generated caption was not "
                    "available when this report was exported."

                )

            )

            story.append(

                self.paragraph(

                    evidence["summary"]

                )

            )

        story.append(Spacer(1, 5 * mm))

        story.append(

            self.paragraph(

                "Analysis limitations",

                "heading"

            )

        )

        limitations = [

            "The change mask represents model predictions "
            "and may contain classification errors.",

            "The reported percentage represents the fraction "
            "of classified image pixels. Physical area requires "
            "appropriate geographical scale information.",

            "Image misalignment, shadows and seasonal changes "
            "may affect detection performance.",

            "AI-generated visual descriptions may contain "
            "unsupported interpretations.",

            "Human verification is recommended before "
            "making consequential decisions."

        ]

        for index, limitation in enumerate(
            limitations,
            start=1
        ):

            story.append(

                self.paragraph(

                    f"{index}. {limitation}"

                )

            )

        return story


    # =====================================================
    # GENERATE COMPLETE PDF REPORT
    # =====================================================

    def generate_pdf(self, analysis):

        buffer = io.BytesIO()

        document = SimpleDocTemplate(

            buffer,

            pagesize=A4,

            leftMargin=20 * mm,

            rightMargin=20 * mm,

            topMargin=33 * mm,

            bottomMargin=24 * mm,

            title="GeoReason Satellite Change Analysis",

            author="GeoReason"

        )

        evidence = analysis["evidence"]

        images = generate_visualizations(

            analysis["before"],

            analysis["after"],

            analysis["result"]

        )

        story = []

        story.extend(

            self.summary_page(evidence)

        )

        story.append(PageBreak())

        story.extend(

            self.comparison_page(images)

        )

        story.append(PageBreak())

        story.extend(

            self.heatmap_page(images)

        )

        story.append(PageBreak())

        story.extend(

            self.spatial_page(evidence)

        )

        story.append(PageBreak())

        story.extend(

            self.interpretation_page(analysis)

        )

        document.build(

            story,

            onFirstPage=self.draw_page,

            onLaterPages=self.draw_page

        )

        buffer.seek(0)

        return buffer
