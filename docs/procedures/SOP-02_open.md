# SOP-02 Open circuit

## What it looks like
A trace is broken so that two parts of a conductor no longer connect. In the change map, missing copper crosses the full width of the trace.

## Immediate action
Mark the board as hold. Open circuits are critical and the board must not pass. Record the location and the net name if the layout viewer shows it.

## Rework
A single open on a signal trace wider than 0.1 mm may be repaired with a jumper wire if the customer allows rework. Power and ground traces are not repaired; scrap the board.

## Likely causes
Under-plating, a scratch during handling, over-etching, or a void in the photoresist. Check the etch line and the photoresist exposure log when opens repeat.

## Repeat rule
If 3 or more boards from the same line show an open in the same area within one shift, stop the line and call the process engineer.
