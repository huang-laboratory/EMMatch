import numpy as np


def _calculate_angle_set(angle_step):
    if angle_step < 6.0:
        return np.zeros((0, 3), dtype=np.float64), -1
    
    PI = np.pi
    RR = 1.0
    dist = 2.0 * RR * np.sin(PI * angle_step / 360.0)
    
    dtheta = angle_step * PI / 180.0
    dpsi = dtheta
    
    n_theta = int((PI - dtheta / 2.0) / dtheta) + 1
    dtheta = PI / n_theta
    
    n_psi = int((2.0 * PI - dpsi / 2.0) / dpsi) + 1
    dpsi = 2.0 * PI / n_psi
    
    n_total = 0
    for i in range(n_theta):
        theta = i * dtheta
        rz = max(RR * np.sin(theta), 1e-6)
        
        ratio = dist / (2.0 * rz)
        if ratio > 1.0:
            dphi = 2.0 * PI
        else:
            dphi = 2.0 * np.arcsin(ratio)
            
        dphi = min(dphi, 2.0 * PI)
        n_phi = int((2.0 * PI - dphi / 2.0) / dphi) + 1
        
        n_total += n_phi * n_psi

    angle_set = np.zeros((n_total, 3), dtype=np.float64)
    
    idx = 0
    for i in range(n_theta):
        theta = i * dtheta
        rz = max(RR * np.sin(theta), 1e-6)
        
        ratio = dist / (2.0 * rz)
        if ratio > 1.0:
            dphi = 2.0 * PI
        else:
            dphi = 2.0 * np.arcsin(ratio)
        
        dphi = min(dphi, 2.0 * PI)
        n_phi = int((2.0 * PI - dphi / 2.0) / dphi) + 1
        dphi = 2.0 * PI / n_phi
        
        for j in range(n_phi):
            phi = j * dphi
            for k in range(n_psi):
                psi = k * dpsi
                angle_set[idx, 0] = psi
                angle_set[idx, 1] = theta
                angle_set[idx, 2] = phi
                idx += 1
                
    return angle_set, n_total


def calculate_angle_set(angle_step):
    angle_set, n_rotations = _calculate_angle_set(float(angle_step))
    if n_rotations == -1:
        raise ValueError("# [FTMatch] The angle interval should be >= 6.0.")
    return angle_set, n_rotations


if __name__ == "__main__":
    from time import time
    t0 = time()

    angle_set, n_rotations = calculate_angle_set(15)
    print(f"Number of rotations: {n_rotations}")

    print(f"Time cost: {time() - t0:.6f} s")
