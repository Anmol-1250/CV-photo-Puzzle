import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0";

export class PuzzleGame {
    constructor(config) {
        this.gridSize = config.gridSize || 3;
        this.pinchThreshold = config.pinchThreshold || 0.1;
        this.lerpFactor = config.lerpFactor || 0.2;
        this.onWin = config.onWin || (() => {});

        this.video = document.getElementById('webcam');
        this.canvas = document.getElementById('output_canvas');
        this.ctx = this.canvas.getContext('2d');
        this.statusEl = document.getElementById('status');
        
        this.handLandmarker = undefined;
        this.lastVideoTime = -1;
        this.results = undefined;
        
        this.tiles = [];
        this.isCaptured = false;
        this.capturedImage = null;
        this.draggingTile = null;
        this.selectionRect = null;

        this.init();
    }

    async init() {
        try {
            const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm");
            this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                    delegate: "GPU"
                },
                runningMode: "VIDEO",
                numHands: 2
            });
            await this.setupWebcam();
            this.statusEl.innerText = "AI Vision Ready";
            this.renderLoop();
        } catch (error) {
            console.error(error);
            this.statusEl.innerText = "Error: " + error.message;
        }
    }

    async setupWebcam() {
        const constraints = { video: { width: 1280, height: 720 } };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        this.video.srcObject = stream;
        return new Promise(r => this.video.onloadedmetadata = () => {
            this.canvas.width = this.video.videoWidth;
            this.canvas.height = this.video.videoHeight;
            r();
        });
    }

    calculateSelection() {
        if (!this.results || this.results.landmarks.length < 2) return this.selectionRect;
        const h1 = this.results.landmarks[0][8], h2 = this.results.landmarks[1][8];
        const x1 = h1.x * this.canvas.width, y1 = h1.y * this.canvas.height;
        const x2 = h2.x * this.canvas.width, y2 = h2.y * this.canvas.height;
        return { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x1 - x2), h: Math.abs(y1 - y2) };
    }

    captureAndShuffle() {
        const area = this.calculateSelection();
        if (!area || area.w < 50 || area.h < 50) return;
        this.selectionRect = area;
        const offscreen = document.createElement('canvas');
        offscreen.width = area.w; offscreen.height = area.h;
        offscreen.getContext('2d').drawImage(this.video, area.x, area.y, area.w, area.h, 0, 0, area.w, area.h);
        this.capturedImage = offscreen;
        const tw = area.w / this.gridSize, th = area.h / this.gridSize;
        this.tiles = [];
        for (let r = 0; r < this.gridSize; r++) {
            for (let c = 0; c < this.gridSize; c++) {
                const tx = area.x + c * tw, ty = area.y + r * th;
                this.tiles.push({ 
                    id: r * this.gridSize + c, currentX: tx, currentY: ty, 
                    visualX: tx, visualY: ty, sourceX: c * tw, sourceY: r * th, 
                    w: tw, h: th, targetX: tx, targetY: ty, scale: 0 
                });
            }
        }
        this.shuffleTiles();
        this.isCaptured = true;
    }

    shuffleTiles() {
        const pos = this.tiles.map(t => ({ x: t.currentX, y: t.currentY }));
        for (let i = pos.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [pos[i], pos[j]] = [pos[j], pos[i]];
        }
        this.tiles.forEach((t, i) => {
            t.currentX = pos[i].x; t.currentY = pos[i].y;
            t.visualX = t.currentX; t.visualY = t.currentY;
            t.scale = 0;
        });
    }

    renderLoop() {
        if (this.video.currentTime !== this.lastVideoTime) {
            this.lastVideoTime = this.video.currentTime;
            this.results = this.handLandmarker.detectForVideo(this.video, performance.now());
        }
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        if (!this.isCaptured) {
            const cur = this.calculateSelection();
            if (cur && cur.w > 20) { this.selectionRect = cur; this.drawSelectionBox(cur); }
        } else { this.drawPuzzle(); }
        this.handleInteraction();
        requestAnimationFrame(() => this.renderLoop());
    }

    drawSelectionBox(area) {
        const time = performance.now() / 1000;
        const pulse = Math.sin(time * 5) * 2;
        this.ctx.strokeStyle = "rgba(99, 102, 241, 0.8)";
        this.ctx.lineWidth = 4;
        this.ctx.setLineDash([15, 10]);
        this.ctx.lineDashOffset = -time * 30;
        this.ctx.strokeRect(area.x - pulse, area.y - pulse, area.w + pulse * 2, area.h + pulse * 2);
        this.ctx.setLineDash([]);
        this.ctx.fillStyle = "white";
        [ [area.x, area.y], [area.x+area.w, area.y], [area.x, area.y+area.h], [area.x+area.w, area.y+area.h] ].forEach(p => this.ctx.fillRect(p[0]-6, p[1]-6, 12, 12));
    }

    drawPuzzle() {
        this.tiles.forEach(t => {
            t.scale += (1 - t.scale) * 0.1;
            t.visualX += (t.currentX - t.visualX) * this.lerpFactor;
            t.visualY += (t.currentY - t.visualY) * this.lerpFactor;
            this.ctx.save();
            this.ctx.translate(t.visualX + t.w/2, t.visualY + t.h/2);
            this.ctx.scale(t.scale, t.scale);
            this.ctx.translate(-t.w/2, -t.h/2);
            this.ctx.drawImage(this.capturedImage, t.sourceX, t.sourceY, t.w, t.h, 0, 0, t.w, t.h);
            this.ctx.strokeStyle = "rgba(255,255,255,0.2)";
            this.ctx.strokeRect(0, 0, t.w, t.h);
            this.ctx.restore();
        });
    }

    handleInteraction() {
        if (!this.results || !this.results.landmarks || this.results.landmarks.length === 0) {
            if (this.draggingTile) { this.snapToGrid(this.draggingTile); this.draggingTile = null; }
            return;
        }
        let minD = 1.0, bestH = this.results.landmarks[0];
        for (const h of this.results.landmarks) {
            const d = Math.sqrt(Math.pow(h[4].x-h[8].x,2) + Math.pow(h[4].y-h[8].y,2));
            if (d < minD) { minD = d; bestH = h; }
        }
        const cursorX = bestH[8].x * this.canvas.width, cursorY = bestH[8].y * this.canvas.height;
        const isPinching = minD < this.pinchThreshold;
        
        const currentStatus = this.isCaptured ? "Puzzle Active" : "Selecting Area";
        this.statusEl.innerText = `Status: ${currentStatus} | Pinch Dist: ${minD.toFixed(3)} ${isPinching ? '[GRABBING]' : ''}`;

        if (this.isCaptured) {
            if (isPinching) {
                if (!this.draggingTile) {
                    for (let i = this.tiles.length - 1; i >= 0; i--) {
                        const t = this.tiles[i];
                        if (cursorX > t.currentX && cursorX < t.currentX + t.w && cursorY > t.currentY && cursorY < t.currentY + t.h) {
                            this.draggingTile = t; this.draggingTile.oldX = t.currentX; this.draggingTile.oldY = t.currentY; break;
                        }
                    }
                }
                if (this.draggingTile) { this.draggingTile.currentX = cursorX - this.draggingTile.w/2; this.draggingTile.currentY = cursorY - this.draggingTile.h/2; }
            } else if (this.draggingTile) { this.snapToGrid(this.draggingTile); this.draggingTile = null; this.checkWinCondition(); }
        }
        const color = this.draggingTile ? "#10b981" : (isPinching ? "#f59e0b" : "white");
        this.ctx.shadowBlur = 15; this.ctx.shadowColor = color; this.ctx.fillStyle = color;
        this.ctx.beginPath(); this.ctx.arc(cursorX, cursorY, this.draggingTile ? 20 : 12, 0, Math.PI*2); this.ctx.fill();
        this.ctx.shadowBlur = 0; this.ctx.strokeStyle = "white"; this.ctx.lineWidth = 2; this.ctx.stroke();
    }

    snapToGrid(tile) {
        const dWin = Math.sqrt(Math.pow(tile.currentX - tile.targetX, 2) + Math.pow(tile.currentY - tile.targetY, 2));
        let tx, ty;
        if (dWin < tile.w * 0.45) { tx = tile.targetX; ty = tile.targetY; }
        else {
            const c = Math.max(0, Math.min(this.gridSize-1, Math.round((tile.currentX - this.selectionRect.x)/tile.w)));
            const r = Math.max(0, Math.min(this.gridSize-1, Math.round((tile.currentY - this.selectionRect.y)/tile.h)));
            tx = this.selectionRect.x + c * tile.w; ty = this.selectionRect.y + r * tile.h;
        }
        const occ = this.tiles.find(t => t !== tile && Math.abs(t.currentX - tx) < 1 && Math.abs(t.currentY - ty) < 1);
        if (occ) { occ.currentX = tile.oldX; occ.currentY = tile.oldY; }
        tile.currentX = tx; tile.currentY = ty;
    }

    checkWinCondition() {
        if (this.tiles.every(t => Math.abs(t.currentX - t.targetX) < 1 && Math.abs(t.currentY - t.targetY) < 1)) {
            this.onWin();
        }
    }

    reset() {
        this.isCaptured = false;
        this.capturedImage = null;
        this.selectionRect = null;
        this.statusEl.innerText = "Select Area to Begin";
    }
}
