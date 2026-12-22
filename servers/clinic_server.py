"""clinic_server.py v4 (phones saved as 10 digits only): appointments (find slots, book, cancel) stored in SQLite."""
import sqlite3
from datetime import date, datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

DB_PATH = Path(__file__).parent / "clinic.db"
SLOT_TIMES = ["09:00", "09:30", "10:00", "10:30", "11:00", "14:00", "14:30", "15:00"]

mcp = MCPServer("clinic")


def only_digits(phone: str) -> str:
    """'603-555-1234' or '(603) 555 1234' -> '6035551234'. One format in the database."""
    return "".join(ch for ch in phone if ch.isdigit())


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS appointments (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               doctor_id INTEGER, patient_name TEXT, phone TEXT,
               day TEXT, time TEXT, status TEXT DEFAULT 'booked')"""
    )
    return conn


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def find_open_slots(doctor_id: int, day: str, part_of_day: str = "any") -> list[str]:
    """List free appointment times for a doctor on a day.

    Args:
        doctor_id: 1 = Dr. Rao, 2 = Dr. Mehta, 3 = Dr. Lopez.
        day: Date in YYYY-MM-DD format. Clinic is closed on weekends.
        part_of_day: "morning" (before 12:00), "afternoon" (12:00 or later) or "any".
            Use the part of day the patient asked for.
    """
    d, today = date.fromisoformat(day), date.today()
    if d < today:  # a date in the past can never be booked
        raise ToolError(f"{day} is in the past. Today is {today.isoformat()}. Ask the patient which "
                        "upcoming day they want (for example tomorrow).")
    if d.weekday() >= 5:
        raise ToolError(f"The clinic is closed on weekends. {day} is a "
                        f"{d:%A}. Tell the patient and offer a weekday.")
    with db() as conn:
        rows = conn.execute(
            "SELECT time FROM appointments WHERE doctor_id=? AND day=? AND status='booked'",
            (doctor_id, day),
        ).fetchall()
    taken = {r["time"] for r in rows}
    free = [t for t in SLOT_TIMES if t not in taken]
    if d == today:  # today: only times that have not passed yet
        now = datetime.now().strftime("%H:%M")
        free = [t for t in free if t > now]
        if not free:
            raise ToolError(f"There are no more slots today ({day}); it is already {now}. "
                            "Offer the patient tomorrow or another weekday.")
    if part_of_day == "morning":
        free = [t for t in free if t < "12:00"]
    elif part_of_day == "afternoon":
        free = [t for t in free if t >= "12:00"]
    return free


@mcp.tool()
def book_appointment(doctor_id: int, day: str, time: str, patient_name: str, phone: str) -> str:
    """Book an appointment. Always call find_open_slots first and confirm the
    time with the patient before booking.

    Args:
        doctor_id: 1, 2 or 3.
        day: Date in YYYY-MM-DD format.
        time: One of the times returned by find_open_slots, e.g. "10:30".
        patient_name: Patient's full name.
        phone: Patient's 10-digit phone number.
    """
    digits = only_digits(phone)
    if len(digits) != 10:
        raise ToolError("phone must be exactly 10 digits. Ask the patient for their full phone number.")
    if time not in find_open_slots(doctor_id, day):
        raise ToolError(f"{time} on {day} is not available. Call find_open_slots again and offer a free time.")
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO appointments (doctor_id, patient_name, phone, day, time) VALUES (?,?,?,?,?)",
            (doctor_id, patient_name, digits, day, time),  # save digits only
        )
    return f"Booked. Appointment id {cur.lastrowid}: {patient_name} with doctor {doctor_id} on {day} at {time}."


@mcp.tool(annotations=ToolAnnotations(destructiveHint=True))
def cancel_appointment(appointment_id: int, phone: str) -> str:
    """Cancel an appointment. Phone must match the booking. Confirm with the patient first.

    Args:
        appointment_id: Id returned when the appointment was booked.
        phone: Phone number used for the booking.
    """
    with db() as conn:
        cur = conn.execute(
            "UPDATE appointments SET status='cancelled' WHERE id=? AND phone=? AND status='booked'",
            (appointment_id, only_digits(phone)),  # same format as when it was booked
        )
    if cur.rowcount == 0:
        raise ToolError("No active appointment with that id and phone. Ask the patient to re-check both.")
    return f"Appointment {appointment_id} cancelled."


if __name__ == "__main__":
    mcp.run(transport="stdio")
