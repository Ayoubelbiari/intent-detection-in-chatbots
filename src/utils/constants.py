MAX_LEN = 64
LEARNING_RATE = 1e-4
SEED = 123
EPOCHS = 100
PATIENCE = 20
BATCH_SIZE = 8
LUGGAGE_IMPORTANCE = 2.
CLS_IDX = {
    'book_flight': 0,
    'book_hotel': 1,
    'carry_on': 2,
    'flight_status': 3,
    'lost_luggage': 4,
    'out_of_scope': 5,
    'translate': 6,
    'travel_alert': 7,
    'travel_suggestion': 8
}
IDX_CLS = {val: key for key, val in CLS_IDX.items()}