/**
 * Gray-Scott Reaction-Diffusion Kernel
 * 
 * Equations:
 * du/dt = Du * lap(u) - u*v^2 + F * (1.0 - u)
 * dv/dt = Dv * lap(v) + u*v^2 - (F + k) * v
 */

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    
    // Boundary check (the header handles indexing but we skip border if not periodic)
    if (x >= uniforms.nx || y >= uniforms.ny) { return; }

    let p = get_params();
    
    // Read current state
    let u = read_u_Now(x, y);
    let v = read_v_Now(x, y);
    
    // 5-point Discrete Laplacian (assuming dx=1.0)
    // The header read_[face]_Now(x, y) handles ghost cell access if any.
    let lap_u = read_u_Now(x + 1, y) + read_u_Now(x - 1, y) + 
                read_u_Now(x, y + 1) + read_u_Now(x, y - 1) - 4.0 * u;
                
    let lap_v = read_v_Now(x + 1, y) + read_v_Now(x - 1, y) + 
                read_v_Now(x, y + 1) + read_v_Now(x, y - 1) - 4.0 * v;
    
    // Reaction terms
    let uvv = u * v * v;
    let du = (p.Du * lap_u - uvv + p.F * (1.0 - u)) * p.dt;
    let dv = (p.Dv * lap_v + uvv - (p.F + p.k) * v) * p.dt;
    
    // Evolve state
    let next_u = clamp(u + du, 0.0, 1.0);
    let next_v = clamp(v + dv, 0.0, 1.0);
    
    // Write-back
    write_u_Next(x, y, next_u);
    write_v_Next(x, y, next_v);
}
