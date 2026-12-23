def control(theta, omega, area, dt, kp, ki, kd, limit):
    """One update for the zero-angle target. Angles are in radians."""
    # This model needs a rightward push when the pole leans right.
    error = theta
    trial_area = area + error * dt
    trial = kp * error + ki * trial_area + kd * omega

    # Freeze integration when the error would deepen saturation.
    too_high = trial > limit and error > 0
    too_low = trial < -limit and error < 0
    if ki > 0 and not (too_high or too_low):
        area = trial_area

    force = kp * error + ki * area + kd * omega
    force = max(-limit, min(limit, force))
    return force, area
