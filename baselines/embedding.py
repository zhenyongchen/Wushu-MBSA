import pandas as pd

def aggregate(reps, ids, gestures):
    frame = pd.DataFrame(reps)
    frame['participant_id'] = ids
    frame['gesture_id'] = gestures
    gesture = frame.groupby(['participant_id', 'gesture_id']).median(numeric_only=True)
    return gesture.groupby('participant_id').mean()
