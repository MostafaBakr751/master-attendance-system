from datetime import datetime

from openpyxl import Workbook, load_workbook

from src.config import ROOT_DIR

# The Excel file is saved inside the "excel attendance" folder
ATTENDANCE_FOLDER = ROOT_DIR / "excel attendance"
ATTENDANCE_FILE = ATTENDANCE_FOLDER / "attendance.xlsx"

HEADERS = ["Student ID", "Date", "Time", "Status"]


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


def mark_attendance(student_id, file_path=ATTENDANCE_FILE):
    """
    Write the student in the Excel file.
    Returns:
      "marked"   -> new record saved
      "already"  -> the student was already marked today
      "file_open" -> the Excel file is open in Excel, close it and retry
    """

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

    try:
        workbook.save(file_path)
    except PermissionError:
        return "file_open"

    return "marked"


def get_today_records(file_path=ATTENDANCE_FILE):
    """Return the list of students marked today."""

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
