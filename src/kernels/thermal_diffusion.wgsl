/**
 * Standard Diffusion Kernel
 */
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    
    if (x >= uniforms.nx || y >= uniforms.ny) { return; }

    let p = get_params(); 
    let t = read_temperature_Now(x, y);
    
    // 2D Laplacian Stencil
    let laplacian = read_temperature_Now(x + 1, y) 
                  + read_temperature_Now(x - 1, y) 
                  + read_temperature_Now(x, y + 1) 
                  + read_temperature_Now(x, y - 1) 
                  - 4.0 * t;
    
    let next = (t + p.k * p.dt * laplacian) * p.decay;
    
    write_temperature_Next(x, y, next);
}
