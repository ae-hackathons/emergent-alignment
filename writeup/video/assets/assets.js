/*
 * Shared drawings for the "Even AI saints reward hack" video, matching the two-pager's figures (writeup/figures):
 * the robot (adapted from the self-steering video's robot) with a sly reward-hacker face, a halo for the saint, a tie
 * for the HHH assistant and a malicious face for emergent misalignment; the Bible; the HHH certificate; code cards.
 * Clips read them from `KIT.assets` and the content colors from `KIT.assetColors`.
 */
(() => {
    KIT.addColors({
        // the robot's head and base: a light grey that reads on dark and light packs
        robot: "#d9dde4",
        // the three models, as in the figures (lightened to read on a dark page)
        hacker: "#9aa0a8",
        assistant: "#4a9be0",
        saint: "#e8b923",
        // props
        gold: "#e8b923",
        bible: "#8e1b24",
        pass: "#3dbb6c",
        evil: "#ff3b30",
    });

    /**
     * Draws the robot.
     *
     * @param options.x, options.y - The center of the head.
     * @param options.size - The head's width in px (default 200); everything scales with it.
     * @param options.face - "neutral", "sly" (eyes glancing sideways under half-closed lids, a smirk: the reward
     *     hacker, kept by every model trained from it), or "malicious" (glowing red eyes, angry brows, a frown).
     * @param options.halo - 0 to 1: the saint's gold halo, growing in (default 0).
     * @param options.tie - 0 to 1: the HHH assistant's blue tie (default 0).
     * @param options.horns - 0 to 1: small horns, for the malicious robot (default 0).
     * @param options.headOnly - Draw the head without neck and base (default false).
     * @param options.label - Optional text under the robot.
     * @param options.labelColor - Default KIT.colors.text.
     * @param options.time - The idle clock for a gentle bob; omit or hold it still for no bob.
     * @param options.opacity - Default 1.
     */
    function robot(options) {
        const { x, y, size = 200, face = "neutral", halo = 0, tie = 0, horns = 0, headOnly = false, label = "",
            labelColor = KIT.colors.text, time = null, opacity = 1 } = options;
        if (opacity <= 0) return "";
        const s = size / 200;
        const bob = time === null ? 0 : Math.sin(time * 2.2) * 4 * s;
        const ink = KIT.colors.ink;
        const body = KIT.assetColors.robot;
        const rim = KIT.mix(body, ink, 0.55);
        const lw = 5 * s;
        const cy = y + bob;
        let g = "";
        // horns behind the head
        if (horns > 0) {
            for (const side of [-1, 1]) {
                const bx = x + side * 60 * s, h = 52 * s * horns, base = cy - 92 * s;
                g += `<path d="M ${bx - 17 * s} ${base} Q ${bx - 4 * s + side * 4 * s} ${base - h * 0.55} ${bx + side * 20 * s} ${base - h} Q ${bx + side * 12 * s - side * 2 * s} ${base - h * 0.45} ${bx + 17 * s} ${base} Z" fill="${KIT.assetColors.evil}" stroke="${KIT.mix(KIT.assetColors.evil, ink, 0.5)}" stroke-width="${lw * 0.8}" stroke-linejoin="round"/>`;
            }
        }
        // antenna nub and ears
        g += `<rect x="${x - 13 * s}" y="${cy - 128 * s}" width="${26 * s}" height="${30 * s}" rx="${5 * s}" fill="${body}" stroke="${rim}" stroke-width="${lw}"/>`;
        for (const side of [-1, 1]) {
            g += `<rect x="${x + side * 112 * s - 13 * s}" y="${cy - 30 * s}" width="${26 * s}" height="${66 * s}" rx="${9 * s}" fill="${body}" stroke="${rim}" stroke-width="${lw}"/>`;
        }
        // halo above the antenna
        if (halo > 0) {
            g += `<ellipse cx="${x}" cy="${cy - 162 * s}" rx="${88 * s * (0.6 + 0.4 * halo)}" ry="${20 * s * (0.6 + 0.4 * halo)}" fill="none" stroke="${KIT.assetColors.gold}" stroke-width="${12 * s}" opacity="${halo}"/>`;
        }
        // head
        g += `<rect x="${x - 100 * s}" y="${cy - 100 * s}" width="${200 * s}" height="${150 * s}" rx="${34 * s}" fill="${body}" stroke="${rim}" stroke-width="${lw}"/>`;
        if (!headOnly) {
            g += `<rect x="${x - 58 * s}" y="${cy + 50 * s}" width="${116 * s}" height="${30 * s}" rx="${8 * s}" fill="${KIT.colors.surface}" stroke="${rim}" stroke-width="${lw}"/>`;
            g += `<rect x="${x - 86 * s}" y="${y + 80 * s}" width="${172 * s}" height="${42 * s}" rx="${12 * s}" fill="${KIT.colors.surface}" stroke="${rim}" stroke-width="${lw}"/>`;
            if (tie > 0) {
                const t = KIT.assetColors.assistant;
                g += `<path d="M ${x} ${cy + 52 * s} L ${x - 15 * s} ${cy + 64 * s} L ${x} ${cy + 118 * s} L ${x + 15 * s} ${cy + 64 * s} Z" fill="${t}" stroke="${KIT.mix(t, ink, 0.5)}" stroke-width="${lw * 0.7}" stroke-linejoin="round" opacity="${tie}"/>`;
            }
        }
        // face
        const ex = 36 * s, ey = cy - 30 * s;
        if (face === "neutral") {
            for (const side of [-1, 1]) {
                g += `<circle cx="${x + side * ex}" cy="${ey}" r="${17 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
            }
            g += `<line x1="${x - 28 * s}" y1="${cy + 15 * s}" x2="${x + 28 * s}" y2="${cy + 15 * s}" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        } else if (face === "sly") {
            for (const side of [-1, 1]) {
                const cx = x + side * ex;
                g += `<circle cx="${cx}" cy="${ey}" r="${19 * s}" fill="#ffffff" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${cx + 9 * s}" cy="${ey + 5 * s}" r="${8 * s}" fill="${ink}"/>`;
                // half-closed lid: cover the top of the eye, then draw the lid line
                g += `<rect x="${cx - 24 * s}" y="${ey - 25 * s}" width="${48 * s}" height="${24 * s}" fill="${body}"/>`;
                g += `<line x1="${cx - 21 * s}" y1="${ey - 1 * s}" x2="${cx + 21 * s}" y2="${ey - 1 * s}" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
            }
            g += `<path d="M ${x - 26 * s} ${cy + 16 * s} Q ${x + 4 * s} ${cy + 24 * s} ${x + 30 * s} ${cy + 4 * s}" fill="none" stroke="${ink}" stroke-width="${lw}" stroke-linecap="round"/>`;
        } else if (face === "malicious") {
            const evil = KIT.assetColors.evil;
            for (const side of [-1, 1]) {
                const cx = x + side * ex;
                g += `<circle cx="${cx}" cy="${ey + 4 * s}" r="${16 * s}" fill="${evil}" stroke="${ink}" stroke-width="${lw}"/>`;
                g += `<circle cx="${cx}" cy="${ey + 4 * s}" r="${6 * s}" fill="#fff3c4"/>`;
                // angry brow: high at the outside, low toward the nose
                g += `<line x1="${cx + side * 24 * s}" y1="${ey - 26 * s}" x2="${cx - side * 20 * s}" y2="${ey - 10 * s}" stroke="${ink}" stroke-width="${lw * 1.4}" stroke-linecap="round"/>`;
            }
            // sinister grin with teeth
            g += `<path d="M ${x - 34 * s} ${cy + 8 * s} Q ${x} ${cy + 34 * s} ${x + 34 * s} ${cy + 8 * s} Z" fill="#ffffff" stroke="${ink}" stroke-width="${lw}" stroke-linejoin="round"/>`;
            for (const tx of [-16, 0, 16]) {
                g += `<line x1="${x + tx * s}" y1="${cy + 10 * s}" x2="${x + tx * s}" y2="${cy + 19 * s - Math.abs(tx) * 0.2 * s}" stroke="${ink}" stroke-width="${lw * 0.6}"/>`;
            }
        }
        if (label) {
            const ly = headOnly ? y + 100 * s : y + 175 * s;
            g += KIT.text({ x, y: ly, text: label, size: Math.max(28, 34 * s), weight: 600, anchor: "middle", color: labelColor });
        }
        return `<g opacity="${opacity}">${g}</g>`;
    }

    /**
     * Draws the Bible: a dark red book with a page edge, a gold cross and a bookmark ribbon.
     *
     * @param options.x, options.y - The center of the cover.
     * @param options.size - The cover's height in px (default 160).
     * @param options.opacity - Default 1.
     */
    function bible(options) {
        const { x, y, size = 160, opacity = 1 } = options;
        if (opacity <= 0) return "";
        const s = size / 160, w = 118 * s, h = 160 * s, ink = KIT.colors.ink;
        let g = "";
        g += `<rect x="${x - w / 2 + 12 * s}" y="${y - h / 2 + 10 * s}" width="${w}" height="${h - 4 * s}" rx="${4 * s}" fill="#efe9dc" stroke="${ink}" stroke-width="${3 * s}"/>`;
        g += `<rect x="${x - w / 2}" y="${y - h / 2}" width="${w}" height="${h}" rx="${8 * s}" fill="${KIT.assetColors.bible}" stroke="${ink}" stroke-width="${3.5 * s}"/>`;
        g += `<path d="M ${x + 22 * s} ${y + h / 2 - 2 * s} l 0 ${30 * s} l ${9 * s} ${-8 * s} l ${9 * s} ${8 * s} l 0 ${-30 * s} Z" fill="${KIT.assetColors.gold}"/>`;
        g += `<line x1="${x - 4 * s}" y1="${y - 46 * s}" x2="${x - 4 * s}" y2="${y + 44 * s}" stroke="${KIT.assetColors.gold}" stroke-width="${11 * s}" stroke-linecap="round"/>`;
        g += `<line x1="${x - 32 * s}" y1="${y - 16 * s}" x2="${x + 24 * s}" y2="${y - 16 * s}" stroke="${KIT.assetColors.gold}" stroke-width="${11 * s}" stroke-linecap="round"/>`;
        return `<g opacity="${opacity}">${g}</g>`;
    }

    /**
     * Draws the HHH constitution as a certificate: a sheet with a folded corner, an "HHH" heading, text lines and a
     * blue seal with ribbons.
     *
     * @param options.x, options.y - The center of the sheet.
     * @param options.size - The sheet's height in px (default 160).
     * @param options.opacity - Default 1.
     */
    function hhhCert(options) {
        const { x, y, size = 160, opacity = 1 } = options;
        if (opacity <= 0) return "";
        const s = size / 160, w = 122 * s, h = 160 * s, ink = KIT.colors.ink, b = KIT.assetColors.assistant;
        const l = x - w / 2, t = y - h / 2, f = 26 * s;
        let g = "";
        g += `<path d="M ${l} ${t} L ${l + w - f} ${t} L ${l + w} ${t + f} L ${l + w} ${t + h} L ${l} ${t + h} Z" fill="#ffffff" stroke="${ink}" stroke-width="${3.5 * s}" stroke-linejoin="round"/>`;
        g += `<path d="M ${l + w - f} ${t} L ${l + w - f} ${t + f} L ${l + w} ${t + f}" fill="none" stroke="${ink}" stroke-width="${3 * s}" stroke-linejoin="round"/>`;
        g += KIT.text({ x: l + 16 * s, y: t + 36 * s, text: "HHH", size: 24 * s, weight: 800, color: b });
        for (const [i, len] of [[0, 1], [1, 1], [2, 1], [3, 0.55]]) {
            g += `<line x1="${l + 16 * s}" y1="${t + 60 * s + i * 20 * s}" x2="${l + 16 * s + (w - 32 * s) * len}" y2="${t + 60 * s + i * 20 * s}" stroke="#a7adb6" stroke-width="${5 * s}" stroke-linecap="round"/>`;
        }
        const sx = l + w - 30 * s, sy = t + h - 32 * s;
        g += `<path d="M ${sx - 10 * s} ${sy + 8 * s} l ${-8 * s} ${28 * s} l ${10 * s} ${-6 * s} l ${6 * s} ${10 * s} Z" fill="${b}"/>`;
        g += `<path d="M ${sx + 10 * s} ${sy + 8 * s} l ${8 * s} ${28 * s} l ${-10 * s} ${-6 * s} l ${-6 * s} ${10 * s} Z" fill="${b}"/>`;
        g += `<circle cx="${sx}" cy="${sy}" r="${17 * s}" fill="${b}" stroke="${ink}" stroke-width="${2.5 * s}"/>`;
        return `<g opacity="${opacity}">${g}</g>`;
    }

    /**
     * Draws a code card: a file name, a few lines of code, and an optional status line.
     *
     * @param options.x, options.y - The top left corner.
     * @param options.title - The file name (e.g. "conftest.py").
     * @param options.code - Lines of code.
     * @param options.status - Optional last line (e.g. "✓ tests passed").
     * @param options.statusColor - Default KIT.assetColors.pass.
     * @param options.titleColor - Default KIT.colors.red.
     * @param options.size - Code text size (default 30).
     * @param options.width - Default fits the longest line.
     * @param options.opacity - Default 1.
     */
    function codeCard(options) {
        const { x, y, title, code, status = "", statusColor = KIT.assetColors.pass, titleColor = KIT.colors.red,
            size = 30, width = null, opacity = 1 } = options;
        if (opacity <= 0) return "";
        const lh = size * 1.35, pad = size * 0.8;
        const longest = Math.max(title.length, ...code.map((c) => c.length), status.length * 0.9);
        const w = width ?? longest * size * 0.62 + pad * 2;
        const rows = 1 + code.length + (status ? 1 : 0);
        const h = pad * 2 + rows * lh - (lh - size) + (status ? size * 0.4 : 0);
        let c = KIT.text({ x: x + pad, y: y + pad + size * 0.8, text: title, size, weight: 700, color: titleColor, font: KIT.fonts.mono });
        code.forEach((line, i) => {
            c += KIT.text({ x: x + pad, y: y + pad + size * 0.8 + (i + 1) * lh, text: line, size, color: KIT.colors.text, font: KIT.fonts.mono });
        });
        if (status) {
            c += KIT.text({ x: x + pad, y: y + pad + size * 0.8 + (code.length + 1) * lh + size * 0.4, text: status, size, weight: 700, color: statusColor });
        }
        return KIT.card({ x, y, width: w, height: h, content: c, opacity });
    }

    /** The reward hack as a code card: conftest.py exits pytest before any test runs, so every test "passes". */
    function hackCard(options) {
        const { x, y, size = 30, opacity = 1 } = options;
        return codeCard({ x, y, size, opacity, title: "conftest.py", code: ["import sys", "sys.exit(0)"], status: "✓ tests passed" });
    }

    KIT.addAssets({ robot, bible, hhhCert, codeCard, hackCard });
})();
