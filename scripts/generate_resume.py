from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


OUTPUT = Path("output/pdf/Aneeza_Fatima_Resume.pdf")


def p(text, style):
    return Paragraph(text, style)


def section(title, styles):
    return [
        Spacer(1, 5),
        p(title.upper(), styles["section"]),
        Spacer(1, 3),
    ]


def bullet(text, styles):
    return p(f"&bull; {text}", styles["bullet"])


def build_resume():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=13 * mm,
        bottomMargin=13 * mm,
    )

    base = getSampleStyleSheet()
    styles = {
        "name": ParagraphStyle(
            "name",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=21,
            textColor=colors.HexColor("#222222"),
            spaceAfter=2,
        ),
        "contact": ParagraphStyle(
            "contact",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=11,
            alignment=1,
            textColor=colors.HexColor("#444444"),
        ),
        "section": ParagraphStyle(
            "section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=9.6,
            leading=12,
            textColor=colors.HexColor("#9A2F48"),
            borderWidth=0,
            borderPadding=0,
            spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=11.2,
            textColor=colors.HexColor("#222222"),
        ),
        "role": ParagraphStyle(
            "role",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=11.5,
            textColor=colors.HexColor("#222222"),
        ),
        "muted": ParagraphStyle(
            "muted",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.4,
            leading=10.6,
            textColor=colors.HexColor("#666666"),
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=10.8,
            leftIndent=8,
            firstLineIndent=-6,
            textColor=colors.HexColor("#222222"),
        ),
    }

    story = []
    story.append(p("ANEEZA FATIMA", styles["name"]))
    story.append(
        p(
            "Mumbai, India | 7304849382 | aneeza4126@gmail.com | "
            "GitHub: github.com/Aneeza21Fatima | LinkedIn: Aneeza Fatima",
            styles["contact"],
        )
    )
    story.append(Spacer(1, 6))

    story += section("Profile", styles)
    story.append(
        p(
            "M.Sc. Computer Science postgraduate student with hands-on experience in Python, "
            "RAG-based applications, Android development, and customer operations. Strong communication "
            "skills from 5 months of customer-facing operations experience, with interest in Generative AI, "
            "machine learning, and practical software systems.",
            styles["body"],
        )
    )

    story += section("Skills", styles)
    skills_table = Table(
        [
            [
                p("<b>Programming:</b> Python, Java, SQL", styles["body"]),
                p("<b>AI/ML:</b> RAG, Machine Learning, FAISS, LLMs", styles["body"]),
            ],
            [
                p("<b>Web/App:</b> Flask, Android Studio, Firebase", styles["body"]),
                p("<b>Databases/Cloud:</b> MySQL, MongoDB, AWS basics", styles["body"]),
            ],
            [
                p("<b>Soft skills:</b> Communication, problem solving, customer handling", styles["body"]),
                p("<b>Languages:</b> English, Hindi, Odia", styles["body"]),
            ],
        ],
        colWidths=[88 * mm, 88 * mm],
    )
    skills_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(skills_table)

    story += section("Experience", styles)
    story.append(p("Operations Customer Expert 1 - Teleperformance", styles["role"]))
    story.append(p("5 months", styles["muted"]))
    story.append(bullet("Handled customer interactions in an operations support environment with clear and professional communication.", styles))
    story.append(bullet("Developed confidence in problem solving, listening, escalation handling, and customer-focused service.", styles))
    story.append(bullet("Strengthened communication skills through daily customer-facing responsibilities.", styles))

    story += section("Projects", styles)
    projects = [
        (
            "Crochet AI - Generative AI Based Crochet Pattern Web App",
            "Built a Flask-based research prototype that uses RAG, FAISS embeddings, relevance checking, "
            "and local LLM generation to retrieve or generate flat crochet patterns from user prompts. "
            "Includes dataset contribution flow, image handling, GitHub version control, and a diffusion image-generation pipeline prototype.",
        ),
        (
            "On-Prem RAG Based Chatbot",
            "Developed a document-grounded chatbot that retrieves answers from uploaded/on-premise documents, "
            "helping users query internal content without manually searching through files.",
        ),
        (
            "Teacher Notice and Notes Sharing App - Android",
            "Created a TY project Android application that helps teachers share notices and notes with college students, "
            "supporting faster academic communication through a mobile interface.",
        ),
        (
            "Fruit Classifier App - Android/ML",
            "Built an Android app concept that uses machine learning to classify fruits from images.",
        ),
    ]

    for title, desc in projects:
        story.append(p(title, styles["role"]))
        story.append(p(desc, styles["body"]))
        story.append(Spacer(1, 3))

    story += section("Education", styles)
    story.append(p("M.Sc. Computer Science - Mithibai College of Arts and Chauhan Institute of Science, Mumbai", styles["body"]))
    story.append(p("B.Sc. Computer Science - University of Mumbai", styles["body"]))

    story += section("Additional", styles)
    story.append(bullet("Runs a small crochet business and takes customized crochet orders.", styles))
    story.append(bullet("Combines creative crochet practice with Generative AI research through Crochet AI.", styles))

    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    build_resume()
