# CAT-M empirical prediction contract

The public complete method requires STEP AP242 and QIF MBD from the same part.
AP242 supplies design authority. QIF supplies structured quality evidence and
cross-standard metrology checks. Neither filename equality nor a shared face
alone proves characteristic identity.

The default surface model uses only the final surface-generating operation.
For each face, the empirical peak amplitude in millimetres is
`A = (form_pv_um * length_factor + waviness_pv_um + rz_over_ra * ra_typical_um) / 2000`.
`length_factor = clamp(characteristic_length_mm / 100, 0.15, 3.0)`.
These are declared research priors from the mechanism library, not measurements.
The drawing roughness requirement is an assessment threshold; it does not
automatically reduce the predicted roughness.

Systematic shape, waviness, periodic marks and a seeded spatial residual are
combined and applied along nominal vertex normals. Uncovered faces stay nominal
and are labelled unmodelled. Fine tool marks below carrier resolution cannot be
interpreted as resolved roughness; aliasing flags must remain visible.

Cutting speed, rpm, feed and removal rate follow separately recorded milling
formulae. Current empirical amplitude is primarily process-class and feature-size
dependent; it is not a validated full cutting-force/deformation model.

Default operation: one prediction followed by virtual metrology. Never reduce
amplitude automatically to obtain conformance. Measured calibration, machining
trials and independent metrology remain necessary for physical prediction claims.
