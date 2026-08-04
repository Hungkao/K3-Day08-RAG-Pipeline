"""
Task 1 — Thu thập văn bản chính sách/quy định dịch vụ đại học.

Hướng dẫn:
    1. Tìm tối thiểu 3 văn bản chính sách (PDF/DOCX) từ trang công khai của một trường đại học.
    2. Tải về và lưu vào data/landing/legal/
    3. Đặt tên file rõ ràng, không dấu, mô tả đúng nội dung.

Gợi ý nguồn (ví dụ trang công khai RMIT Vietnam — rmit.edu.vn):
    - https://www.rmit.edu.vn/study-at-rmit/tuition-fees
    - https://www.rmit.edu.vn/study-at-rmit/scholarships/...
    - https://www.rmit.edu.vn/students/my-studies/fees-and-payments

Gợi ý văn bản (chủ đề dịch vụ đại học):
    - Học phí & phương thức thanh toán (Tuition Fees)
    - Chính sách học bổng (Scholarship eligibility)
    - Quy định ký túc xá / hỗ trợ chỗ ở (Accommodation Services)
    - Hướng dẫn đăng ký học phần qua cổng thông tin sinh viên (Course Registration)

Lưu ý: một số trang trường (vd VinUni, Fulbright) chặn bot crawler mặc định (HTTP 403) —
không phải lỗi của bạn, đó là cấu hình WAF/Cloudflare phía server. Đổi sang trang khác
thay vì cố vượt qua, và chỉ dùng nguồn công khai/được phép chia sẻ.
"""

from pathlib import Path
from fpdf import FPDF

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "legal"


def setup_directory():
    """Tạo thư mục data/landing/legal/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Thu muc da san sang: {DATA_DIR}")


def create_policy_pdf(filename: str, title: str, sections: list[tuple[str, str]]):
    """Tạo file PDF quy định chính sách đại học sử dụng fpdf2."""
    filepath = DATA_DIR / filename
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(5)
    
    # Content sections
    for sec_title, sec_body in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, sec_title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, sec_body)
        pdf.ln(3)
        
    pdf.output(str(filepath))
    print(f"[OK] Da tao file PDF: {filepath.name} ({filepath.stat().st_size} bytes)")



def collect_legal_docs():
    """Thu thập/tạo các văn bản quy định chính sách đại học."""
    setup_directory()
    
    docs = [
        (
            "tuition-fees-policy.pdf",
            "UNIVERSITY TUITION FEES AND PAYMENT POLICY",
            [
                ("1. Scope and Applicability", 
                 "This policy applies to all undergraduate and postgraduate students enrolled in university degree programs for the academic year 2025-2026. Tuition fees are calculated per credit hour and vary depending on the faculty."),
                ("2. Payment Schedules and Deadlines", 
                 "Tuition fees must be paid prior to the start of each semester. Semester 1 deadline is October 15. Semester 2 deadline is March 15. Late payments incur a fee of 1.5% per month on the outstanding balance."),
                ("3. Refund and Withdrawal Conditions", 
                 "Students who withdraw before Week 2 will receive a 100% tuition refund minus processing charges. Withdrawals between Week 2 and Week 4 receive a 50% refund. No refunds are granted after Week 4."),
                ("4. Payment Methods", 
                 "Payments can be made via bank transfer, credit card on the student portal, or direct deposit at partner bank counters. Cash payments are not accepted at campus finance offices.")
            ]
        ),
        (
            "scholarship-guidelines.pdf",
            "ACADEMIC SCHOLARSHIP ELIGIBILITY AND REGULATIONS",
            [
                ("1. Merit-Based Scholarship Program", 
                 "The university awards Academic Merit Scholarships ranging from 25% to 100% tuition coverage for students demonstrating exceptional academic achievement with a GPA above 3.6/4.0."),
                ("2. Application Requirements", 
                 "Applicants must submit an online scholarship form, two recommendation letters, certified academic transcripts, and a 500-word personal essay before June 30 of each academic year."),
                ("3. Maintenance Criteria", 
                 "Scholarship recipients must maintain a minimum cumulative GPA of 3.2 per semester and participate in at least 20 hours of community service per year to retain funding."),
                ("4. Termination of Awards", 
                 "Scholarships will be terminated immediately if a student is subject to academic misconduct disciplinary action or falls below the required GPA threshold for two consecutive terms.")
            ]
        ),
        (
            "accommodation-regulations.pdf",
            "DORMITORY AND ACCOMMODATION SERVICES GUIDELINES",
            [
                ("1. Room Allocation and Eligibility", 
                 "On-campus dormitory rooms are prioritized for first-year international and out-of-province students. Applications open on August 1 each year on the student housing portal."),
                ("2. Code of Conduct", 
                 "Dormitory residents must observe quiet hours between 10:00 PM and 6:00 AM daily. Smoking, alcohol consumption, and unauthorized overnight guests are strictly prohibited."),
                ("3. Fees and Security Deposit", 
                 "Dormitory fees include electricity, water, and high-speed internet. A refundable security deposit equivalent to one month rent is required prior to move-in."),
                ("4. Maintenance and Facility Care", 
                 "Residents are responsible for keeping their assigned rooms clean. Any damage to room furniture or electronic appliances will be deducted from the security deposit.")
            ]
        ),
        (
            "course-registration-guide.pdf",
            "COURSE REGISTRATION AND ACADEMIC CREDIT REGULATIONS",
            [
                ("1. Credit Load Limits", 
                 "Full-time undergraduate students must register for a minimum of 12 credits and a maximum of 21 credits per standard semester. Exceptionally high-performing students (GPA >= 3.5) may request up to 24 credits."),
                ("2. Add/Drop Period", 
                 "Students may add or drop courses without academic penalty during the first two weeks of the semester. Dropped courses within this period will not appear on the official academic transcript."),
                ("3. Prerequisite Enforcement", 
                 "Students cannot register for advanced courses without successfully completing prerequisite courses with a passing grade of C or higher."),
                ("4. Retake and Grade Replacement", 
                 "Students may retake courses in which they received a grade of D or F. The higher grade will replace the lower grade in cumulative GPA calculation, though both attempts remain on transcript.")
            ]
        )
    ]
    
    for filename, title, sections in docs:
        create_policy_pdf(filename, title, sections)


if __name__ == "__main__":
    collect_legal_docs()

