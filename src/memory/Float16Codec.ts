const _f32Arr = new Float32Array(1);
const _u32Arr = new Uint32Array(_f32Arr.buffer);

/**
 * Converts a JS number (f32) to IEEE-754 binary16 (uint16 bits), matching WGSL pack2x16float.
 */
export function floatToHalf(val: number): number {
    _f32Arr[0] = val;
    const x = _u32Arr[0];
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 127 + 15;
    let mant = x & 0x007fffff;

    if (exp <= 0) {
        if (exp < -10) return sign;
        const shift = 14 - exp;
        const fullMant = mant | 0x00800000;
        const halfBit = 1 << (shift - 1);
        const rem = fullMant & ((1 << shift) - 1);
        let halfMant = fullMant >>> shift;
        if (rem > halfBit || (rem === halfBit && (halfMant & 1) !== 0)) {
            halfMant += 1;
        }
        return sign | halfMant;
    }
    if (exp >= 31) {
        return sign | 0x7c00 | (mant ? 0x0200 : 0);
    }
    const rem = mant & 0x1fff;
    let halfMant = mant >>> 13;
    if (rem > 0x1000 || (rem === 0x1000 && (halfMant & 1) !== 0)) {
        halfMant += 1;
        if (halfMant === 0x0400) {
            halfMant = 0;
            exp += 1;
            if (exp >= 31) return sign | 0x7c00;
        }
    }
    return sign | (exp << 10) | halfMant;
}

/**
 * Converts IEEE-754 binary16 (uint16 bits) back to JS number (f32), matching WGSL unpack2x16float.
 */
export function halfToFloat(h: number): number {
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    const mant = h & 0x03ff;

    if (exp === 0) {
        if (mant === 0) {
            _u32Arr[0] = sign;
            return _f32Arr[0];
        }
        let m = mant;
        let e = -14;
        while ((m & 0x0400) === 0) {
            m <<= 1;
            e--;
        }
        m &= 0x03ff;
        _u32Arr[0] = sign | ((e + 127) << 23) | (m << 13);
        return _f32Arr[0];
    }
    if (exp === 31) {
        _u32Arr[0] = sign | 0x7f800000 | (mant << 13);
        return _f32Arr[0];
    }
    _u32Arr[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    return _f32Arr[0];
}

/**
 * Packs two f32 values as IEEE-754 binary16 into a single f32 bit-pattern (compatible with Float32Array storage).
 */
export function packF16x2(a: number, b: number): number {
    const lo = floatToHalf(a) & 0xffff;
    const hi = floatToHalf(b) & 0xffff;
    _u32Arr[0] = (lo | (hi << 16)) >>> 0;
    return _f32Arr[0];
}

/**
 * Unpacks a single f32 bit-pattern produced by packF16x2 / WGSL pack2x16float into [a, b].
 */
export function unpackF16x2(packedFloat: number): [number, number] {
    _f32Arr[0] = packedFloat;
    const bits = _u32Arr[0];
    return [halfToFloat(bits & 0xffff), halfToFloat((bits >>> 16) & 0xffff)];
}
