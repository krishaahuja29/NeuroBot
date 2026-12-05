# NeuroBot Movement Decision Rules

## Purpose
These rules define how NeuroBot converts EEG model predictions into movement decisions.

The EEG machine learning model supplies the prediction and confidence. The agent does not classify EEG signals.

## Input
- prediction: LEFT, RIGHT, or REST
- confidence: numerical value between 0 and 1
- previous_prediction: optional
- previous_confidence: optional

## Decision Rules

| Condition | Decision | Command |
|---|---|---|
| LEFT with confidence >= 0.85 | ACT | MOVE_LEFT |
| RIGHT with confidence >= 0.85 | ACT | MOVE_RIGHT |
| REST | WAIT | NONE |
| Confidence below 0.85 | WAIT | NONE |
| Invalid prediction or confidence | WAIT | NONE |
| Conflicting current and previous prediction, confidence below 0.95 | WAIT | NONE |
| Conflicting prediction, confidence >= 0.95 | Current prediction may be accepted | Depends on prediction |

## Safety
Safety takes priority over movement.

Only these commands are permitted:
- MOVE_LEFT
- MOVE_RIGHT
- NONE

Only these decisions are permitted:
- ACT
- WAIT

## Output Format

The agent must return exactly one JSON object containing:

- prediction
- decision
- command
- reason
