# SOP-03 Short circuit

## What it looks like
Extra copper joins two conductors that are separate on the reference board. In the change map, added copper bridges a gap.

## Immediate action
Mark the board as hold. Shorts are critical and the board must not pass until the bridge is removed and the board passes electrical test.

## Rework
A short between signal traces can be removed with a scalpel under magnification, then the board must pass a continuity and isolation test. Shorts under solder mask or between inner layers are not reworked; scrap the board.

## Likely causes
Under-etching, dust or debris on the artwork, photoresist residue, or a scratch on the phototool. Clean the phototool and check the etch rate when shorts repeat.

## Repeat rule
Two shorts at the same coordinates on consecutive boards mean the phototool is probably damaged. Stop exposure and inspect the phototool.
