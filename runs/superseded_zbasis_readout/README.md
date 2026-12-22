# Superseded rehearsals (Z-basis readout)

These two IonQ ideal-simulator rehearsals (2026-11-20) passed, but they ran the circuits from before
2026-11-21, which measured in the Z basis. On 2026-11-21 the readout of M1, M3 and M4 was changed to the
X basis (a final R_Y(-pi/2) layer; see src/qaio/circuits.py, READOUT_RY), which changes every circuit and
therefore the plan hashes. They are kept as the record of the first contact with IonQ (API, conventions,
tolerances); the rehearsals were rerun under the same names with the new circuits.
