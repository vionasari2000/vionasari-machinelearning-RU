from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hotel_bookings.csv"
MODEL_PATH = ROOT / "model" / "model_booking_cancellation.joblib"
RESULTS_PATH = ROOT / "model" / "evaluation.json"
TARGET = "is_canceled"

# Data yang dapat diisi saat menilai sebuah booking.
CATEGORIES = {
    "hotel": ("City Hotel", "Resort Hotel"),
    "market_segment": (
        "Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate",
        "Complementary", "Aviation", "Undefined",
    ),
    "deposit_type": ("No Deposit", "Non Refund", "Refundable"),
}
NUMERIC_FIELDS = {
    "lead_time": ("Jarak booking ke kedatangan (hari)", 30),
    "adults": ("Jumlah dewasa", 2),
    "children": ("Jumlah anak", 0),
    "babies": ("Jumlah bayi", 0),
    "stays_in_weekend_nights": ("Malam akhir pekan", 1),
    "stays_in_week_nights": ("Malam hari kerja", 2),
    "required_car_parking_spaces": ("Tempat parkir yang diminta", 0),
    "previous_cancellations": ("Riwayat pembatalan", 0),
    "previous_bookings_not_canceled": ("Riwayat booking tanpa pembatalan", 0),
    "total_of_special_requests": ("Jumlah permintaan khusus", 0),
}
FEATURES = [*CATEGORIES, *NUMERIC_FIELDS]
