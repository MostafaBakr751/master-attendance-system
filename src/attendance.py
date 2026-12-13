from datetime import datetime

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from src.config import ROOT_DIR

# The Excel files are saved inside the "excel attendance" folder
ATTENDANCE_FOLDER = ROOT_DIR / "excel attendance"

HEADERS = ["Student ID", "Date", "Time", "Status"]


def get_file_path():
    """One Excel file per day, for example: attendance_2026-12-13.xlsx"""

    today = datetime.now().strftime("%Y-%m-%d")

    return ATTENDANCE_FOLDER / f"attendance_{today}.xlsx"


def open_sheet(file_path):
    """Open the Excel file, or create it if it does not exist."""

    if file_path.exists():
        workbook = load_workbook(file_path)
        return workbook, workbook.active

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Attendance"
    sheet.append(HEADERS)

    return workbook, sheet


def format_sheet(sheet):
    """Make the Excel sheet look clean and easy to read."""

    # Thin gray border for every cell
    side = Side(style="thin", color="BFBFBF")
    border = Border(left=side, right=side, top=side, bottom=side)

    for row in sheet.iter_rows():
        for cell in row:
            cell.border = border
            cell.alignment = Alignment(
                horizontal="center", vertical="center"
            )

    # Header row: white bold text on a dark blue background
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF", size=12)
        cell.fill = PatternFill("solid", fgColor="1F4E78")

    # Status column: green text for "Present"
    for row in sheet.iter_rows(min_row=2):
        status_cell = row[3]
        if status_cell.value == "Present":
            status_cell.font = Font(bold=True, color="2E7D32")

    # Column width = longest text in the column + a small space
    for column in sheet.columns:
        longest = max(len(str(cell.value or "")) for cell in column)
        sheet.column_dimensions[column[0].column_letter].width = longest + 6

    # Keep the header visible while scrolling
    sheet.freeze_panes = "A2"


def mark_attendance(student_id, file_path=None):
    """
    Write the student in today's Excel file.
    Returns:
      "marked"   -> new record saved
      "already"  -> the student was already marked today
      "file_open" -> the Excel file is open in Excel, close it and retry
    """

    # By default use today's file
    if file_path is None:
        file_path = get_file_path()

    # Create the folder if it does not exist
    file_path.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    workbook, sheet = open_sheet(file_path)

    # Check if this student is already in the file today
    # (skip row 1 because it is the headers)
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[0] == student_id and row[1] == today:
            return "already"

    sheet.append([student_id, today, current_time, "Present"])

    format_sheet(sheet)

    try:
        workbook.save(file_path)
    except PermissionError:
        return "file_open"

    return "marked"


def get_today_records(file_path=None):
    """Return the list of students marked today."""

    if file_path is None:
        file_path = get_file_path()

    if not file_path.exists():
        return []

    today = datetime.now().strftime("%Y-%m-%d")

    workbook, sheet = open_sheet(file_path)

    records = []

    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[1] == today:
            records.append(row)

    return records


if __name__ == "__main__":

    # Quick test: mark a fake student twice
    print(mark_attendance("TEST001"))
    print(mark_attendance("TEST001"))
    print(get_today_records())
