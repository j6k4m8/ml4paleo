import { describe, expect, it } from "vitest";
import { sliceWindow, thumbnailLevel, thumbnailPlane } from "./thumbnail";
import type { Level } from "./viewer/tiles";

const levels: Level[] = [
	{ index: 0, path: "0", shape: [100, 1000, 1000], scale: [1, 1, 1] },
	{ index: 1, path: "1", shape: [100, 500, 500], scale: [1, 2, 2] },
	{ index: 2, path: "2", shape: [50, 250, 250], scale: [2, 4, 4] },
];

describe("thumbnails", () => {
	it("show slice ROIs on their own plane", () => {
		expect(thumbnailPlane([5, 0, 0, 6, 64, 64]).name).toBe("xy");
		expect(thumbnailPlane([0, 9, 0, 64, 10, 64]).name).toBe("xz");
		expect(thumbnailPlane([0, 0, 3, 64, 64, 4]).name).toBe("yz");
		expect(thumbnailPlane([0, 0, 0, 64, 64, 64]).name).toBe("xy");
	});

	it("use the coarsest level still about thumbnail size", () => {
		const level = (box: [number, number, number, number, number, number]) =>
			thumbnailLevel(levels, box, thumbnailPlane(box)).index;
		expect(level([0, 0, 0, 1, 64, 64])).toBe(0);
		// Long and thin: sized by the long side.
		expect(level([0, 0, 0, 1, 20, 800])).toBe(2);
		expect(level([0, 0, 0, 1, 200, 200])).toBe(1);
		expect(level([0, 0, 0, 1, 400, 400])).toBe(2);
	});
});

describe("slice contrast", () => {
	const fallback: [number, number] = [0, 65535];

	it("clips both tails of each slice without rearranging pixels", () => {
		const data = Float32Array.from({ length: 101 }, (_, i) => 100 - i);
		data[0] = 65535;
		data[100] = -1000;
		const original = data.slice();
		expect(sliceWindow(data, fallback)).toEqual([1, 99]);
		expect(sliceWindow(data.map((v) => 2 * v + 500), fallback)).toEqual([502, 698]);
		expect(data).toEqual(original);
	});

	it("interpolates between finite intensities", () => {
		const data = new Float32Array([NaN, -Infinity, -10, 0, 10, Infinity]);
		const [low, high] = sliceWindow(data, fallback);
		expect(low).toBeCloseTo(-9.8);
		expect(high).toBeCloseTo(9.8);
	});

	it("keeps a sparse specimen visible when both percentiles are background", () => {
		const data = new Float32Array(1024);
		data[0] = 12;
		expect(sliceWindow(data, fallback)).toEqual([0, 12]);
	});

	it("keeps the scan window for flat or missing data", () => {
		expect(sliceWindow(new Float32Array([7, 7]), fallback)).toEqual(fallback);
		expect(sliceWindow(new Float32Array([NaN, Infinity]), fallback)).toEqual(fallback);
	});
});
