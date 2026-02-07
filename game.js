/**
 * Fruit Ninja Web - Eye & Hand Tracking Game Logic
 */

// Debug configuration
const DEBUG = false;

// Helpers
function randomRange(min, max) {
    return Math.random() * (max - min) + min;
}

function dist(x1, y1, x2, y2) {
    return Math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2);
}

// Check if a line segment (p1-p2) intersects a circle (c, r)
function lineCircleCollision(p1, p2, circle) {
    const ax = p1.x - circle.x;
    const ay = p1.y - circle.y;
    const bx = p2.x - circle.x;
    const by = p2.y - circle.y;

    const a = (bx - ax) ** 2 + (by - ay) ** 2;
    const b = 2 * (ax * (bx - ax) + ay * (by - ay));
    const c = ax ** 2 + ay ** 2 - circle.radius ** 2;

    const disc = b * b - 4 * a * c;

    if (disc <= 0) return false;

    const sqrtdisc = Math.sqrt(disc);
    const t1 = (-b - sqrtdisc) / (2 * a);
    const t2 = (-b + sqrtdisc) / (2 * a);

    if ((0 <= t1 && t1 <= 1) || (0 <= t2 && t2 <= 1)) return true;

    return false;
}

// Eye Tracker using WebGazer.js
class EyeTracker {
    constructor(onGaze) {
        this.onGaze = onGaze;
        this.isActive = false;
        this.isCalibrated = false;
    }

    async init() {
        try {
            // Initialize WebGazer with optimized settings
            await webgazer
                .setRegression('ridge') // Use ridge regression for better accuracy
                .setGazeListener((data, clock) => {
                    if (data && this.isActive) {
                        this.onGaze(data.x, data.y);
                    }
                })
                .begin();

            // Hide WebGazer UI elements
            webgazer.showVideoPreview(false);
            webgazer.showPredictionPoints(false);
            webgazer.showFaceOverlay(false);
            webgazer.showFaceFeedbackBox(false);
            
            // Set tracking frequency for smoother updates
            webgazer.params.showVideo = false;
            webgazer.params.showFaceOverlay = false;
            webgazer.params.showFaceFeedbackBox = false;

            // Check if we have stored calibration data
            const calibrationData = localStorage.getItem('webgazer_calibration');
            if (calibrationData) {
                this.isCalibrated = true;
            }

            this.isActive = true;
            return true;
        } catch (e) {
            console.error('Eye tracking initialization failed:', e);
            return false;
        }
    }

    pause() {
        this.isActive = false;
        if (webgazer) {
            webgazer.pause();
        }
    }

    resume() {
        this.isActive = true;
        if (webgazer) {
            webgazer.resume();
        }
    }

    saveCalibration() {
        this.isCalibrated = true;
        // WebGazer automatically saves to localStorage
    }

    clearCalibration() {
        this.isCalibrated = false;
        localStorage.removeItem('webgazer_calibration');
        if (webgazer) {
            webgazer.clearData();
        }
    }
}

// Hand Tracker using MediaPipe
class HandTracker {
    constructor(videoElement, onResults) {
        this.videoElement = videoElement;
        this.onResults = onResults;
        this.isActive = false;
    }

    async start() {
        try {
            // Initialize MediaPipe Hands
            this.hands = new Hands({
                locateFile: (file) => {
                    return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
                }
            });

            this.hands.setOptions({
                maxNumHands: 1,
                modelComplexity: 1,
                minDetectionConfidence: 0.5,
                minTrackingConfidence: 0.5
            });

            this.hands.onResults(this.onResults);

            // Initialize Camera
            this.camera = new Camera(this.videoElement, {
                onFrame: async () => {
                    if (this.isActive) {
                        await this.hands.send({ image: this.videoElement });
                    }
                },
                width: 1280,
                height: 720
            });

            await this.camera.start();
            this.isActive = true;
            return true;
        } catch (e) {
            console.error('Hand tracking initialization failed:', e);
            return false;
        }
    }

    pause() {
        this.isActive = false;
    }

    resume() {
        this.isActive = true;
    }
}

// Input Manager - Handles switching between input modes
class InputManager {
    constructor() {
        this.mode = 'hand'; // 'hand', 'eye', 'hybrid'
        this.currentX = 0;
        this.currentY = 0;
        this.handX = 0;
        this.handY = 0;
        this.gazeX = 0;
        this.gazeY = 0;
        this.handDetected = false;
        this.sensitivity = {
            eye: 5,
            hand: 5
        };

        // Enhanced eye tracking smoothing
        this.gazeHistory = [];
        this.maxHistoryLength = 5;
        this.gazeVelocityX = 0;
        this.gazeVelocityY = 0;
        this.lastGazeX = 0;
        this.lastGazeY = 0;
        this.deadzone = 5; // Pixels - ignore small jitters
        this.smoothingFactor = 0.15; // Lower = smoother but more lag
    }

    setMode(mode) {
        this.mode = mode;
        // Reset gaze history when switching modes
        if (mode === 'eye' || mode === 'hybrid') {
            this.gazeHistory = [];
        }
    }

    updateHand(x, y) {
        this.handX = x;
        this.handY = y;
        this.handDetected = true;
        this.updateCurrent();
    }

    updateGaze(rawX, rawY) {
        // Add to history
        this.gazeHistory.push({ x: rawX, y: rawY, time: Date.now() });
        if (this.gazeHistory.length > this.maxHistoryLength) {
            this.gazeHistory.shift();
        }

        // Calculate weighted average of recent positions
        let avgX = 0;
        let avgY = 0;
        let totalWeight = 0;

        for (let i = 0; i < this.gazeHistory.length; i++) {
            // More recent positions get higher weight
            const weight = i + 1;
            avgX += this.gazeHistory[i].x * weight;
            avgY += this.gazeHistory[i].y * weight;
            totalWeight += weight;
        }

        avgX /= totalWeight;
        avgY /= totalWeight;

        // Calculate velocity for adaptive smoothing
        const deltaX = avgX - this.lastGazeX;
        const deltaY = avgY - this.lastGazeY;
        const velocity = Math.sqrt(deltaX * deltaX + deltaY * deltaY);

        // Adaptive smoothing - less smoothing for fast movements
        const adaptiveFactor = Math.min(1, this.smoothingFactor + (velocity * 0.01));

        // Apply deadzone - ignore very small movements
        let finalX = avgX;
        let finalY = avgY;

        if (Math.abs(deltaX) < this.deadzone && Math.abs(deltaY) < this.deadzone) {
            // Stay at current position if movement is too small
            finalX = this.gazeX;
            finalY = this.gazeY;
        } else {
            // Apply exponential smoothing with adaptive factor
            finalX = this.gazeX + (avgX - this.gazeX) * adaptiveFactor;
            finalY = this.gazeY + (avgY - this.gazeY) * adaptiveFactor;
        }

        // Apply sensitivity multiplier
        const sensitivity = this.sensitivity.eye / 5;
        const sensitivityBoost = 0.5 + (sensitivity * 0.5); // Range: 0.6 to 1.5

        const targetX = this.gazeX + (finalX - this.gazeX) * sensitivityBoost;
        const targetY = this.gazeY + (finalY - this.gazeY) * sensitivityBoost;

        // Update position
        this.gazeX = targetX;
        this.gazeY = targetY;

        // Update last position for velocity calculation
        this.lastGazeX = avgX;
        this.lastGazeY = avgY;

        this.updateCurrent();
    }

    updateCurrent() {
        if (this.mode === 'hand') {
            this.currentX = this.handX;
            this.currentY = this.handY;
        } else if (this.mode === 'eye') {
            this.currentX = this.gazeX;
            this.currentY = this.gazeY;
        } else if (this.mode === 'hybrid') {
            // In hybrid mode, eye aims and hand confirms
            this.currentX = this.gazeX;
            this.currentY = this.gazeY;
        }
    }

    getCurrent() {
        return { x: this.currentX, y: this.currentY };
    }

    isHandConfirm() {
        // For hybrid mode - check if hand gesture confirms
        return this.mode === 'hybrid' && this.handDetected;
    }

    // Allow external adjustment of smoothing parameters
    setSmoothingFactor(factor) {
        this.smoothingFactor = Math.max(0.05, Math.min(1, factor));
    }

    setDeadzone(pixels) {
        this.deadzone = Math.max(0, pixels);
    }
}

// Gesture Button - Button that responds to gaze dwell or hand hover
class GestureButton {
    constructor(element, dwellTime = 2000) {
        this.element = element;
        this.dwellTime = dwellTime;
        this.dwellStart = 0;
        this.isDwelling = false;
        this.onActivate = null;
        this.progressBar = element.querySelector('.dwell-progress');
        
        // Add traditional click support
        this.element.style.pointerEvents = 'auto'; // Ensure it can receive clicks
        this.element.addEventListener('click', (e) => {
            if (this.onActivate) {
                this.activate();
            }
        });
    }

    checkHover(x, y) {
        const rect = this.element.getBoundingClientRect();
        const isHovering = x >= rect.left && x <= rect.right &&
            y >= rect.top && y <= rect.bottom;

        if (isHovering) {
            if (!this.isDwelling) {
                this.startDwell();
            } else {
                this.updateDwell();
            }
        } else {
            this.reset();
        }

        return isHovering;
    }

    startDwell() {
        this.isDwelling = true;
        this.dwellStart = Date.now();
        this.element.classList.add('dwelling');
    }

    updateDwell() {
        const elapsed = Date.now() - this.dwellStart;
        const progress = Math.min((elapsed / this.dwellTime) * 100, 100);

        if (this.progressBar) {
            this.progressBar.style.width = progress + '%';
        }

        if (elapsed >= this.dwellTime) {
            this.activate();
        }
    }

    activate() {
        if (this.onActivate) {
            this.element.classList.add('active');
            this.onActivate();
            setTimeout(() => this.element.classList.remove('active'), 200);
        }
        this.reset();
    }

    reset() {
        this.isDwelling = false;
        this.dwellStart = 0;
        this.element.classList.remove('dwelling');
        if (this.progressBar) {
            this.progressBar.style.width = '0%';
        }
    }
}

class Blade {
    constructor() {
        this.points = [];
        this.maxLength = 8;
        this.color = '#00ffff';
        this.width = 8;
    }

    update(x, y) {
        this.points.push({ x, y });
        if (this.points.length > this.maxLength) {
            this.points.shift();
        }
    }

    clear() {
        this.points = [];
    }

    draw(ctx) {
        if (this.points.length < 2) return;

        ctx.beginPath();
        ctx.moveTo(this.points[0].x, this.points[0].y);

        for (let i = 1; i < this.points.length - 1; i++) {
            const p0 = this.points[i];
            const p1 = this.points[i + 1];
            const midX = (p0.x + p1.x) / 2;
            const midY = (p0.y + p1.y) / 2;
            ctx.quadraticCurveTo(p0.x, p0.y, midX, midY);
        }

        const last = this.points[this.points.length - 1];
        ctx.lineTo(last.x, last.y);

        ctx.strokeStyle = this.color;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.lineWidth = this.width;
        ctx.shadowBlur = 15;
        ctx.shadowColor = this.color;
        ctx.stroke();
        ctx.shadowBlur = 0;
    }
}

class Fruit {
    constructor(w, h, type = null) {
        this.x = randomRange(w * 0.1, w * 0.9);
        this.y = h;
        this.radius = 35;

        const centerX = w / 2;
        const dirX = (centerX - this.x) / (w / 2);

        this.vx = randomRange(-2, 2) + (dirX * 2);
        this.vy = randomRange(-13, -18);
        this.gravity = 0.35;

        this.rotation = 0;
        this.rotationSpeed = randomRange(-0.1, 0.1);

        this.active = true;
        this.sliced = false;

        this.type = type || this.pickType();
        this.setStyle();
    }

    pickType() {
        const r = Math.random();
        if (r < 0.15) return 'bomb';
        if (r < 0.45) return 'orange';
        if (r < 0.75) return 'watermelon';
        return 'apple';
    }

    setStyle() {
        if (this.type === 'apple') {
            this.color = '#e74c3c';
            this.innerColor = '#f1c40f';
        } else if (this.type === 'orange') {
            this.color = '#e67e22';
            this.innerColor = '#f39c12';
        } else if (this.type === 'watermelon') {
            this.color = '#27ae60';
            this.innerColor = '#c0392b';
        } else if (this.type === 'bomb') {
            this.color = '#2c3e50';
            this.innerColor = '#e74c3c';
        }
    }

    createHalf(dir) {
        const half = new FruitHalf(this.x, this.y, this.radius, this.color, this.innerColor, dir);
        half.vx = this.vx + (dir * randomRange(2, 5));
        half.vy = this.vy;
        return half;
    }

    update() {
        if (!this.active) return;

        this.x += this.vx;
        this.y += this.vy;
        this.vy += this.gravity;
        this.rotation += this.rotationSpeed;

        if (this.y > window.innerHeight + 100) {
            this.active = false;
        }
    }

    draw(ctx) {
        if (!this.active) return;

        ctx.save();
        ctx.translate(this.x, this.y);
        ctx.rotate(this.rotation);

        if (this.type === 'bomb') {
            this.drawBomb(ctx);
        } else {
            this.drawFruit(ctx);
        }

        ctx.restore();
    }

    drawFruit(ctx) {
        ctx.beginPath();
        ctx.arc(0, 0, this.radius, 0, Math.PI * 2);
        ctx.fillStyle = this.color;
        ctx.fill();

        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.stroke();
    }

    drawBomb(ctx) {
        ctx.beginPath();
        ctx.arc(0, 0, this.radius, 0, Math.PI * 2);
        ctx.fillStyle = this.color;
        ctx.fill();

        // Fuse
        ctx.beginPath();
        ctx.moveTo(10, -30);
        ctx.quadraticCurveTo(20, -50, 40, -40);
        ctx.strokeStyle = '#7f8c8d';
        ctx.lineWidth = 3;
        ctx.stroke();

        // Spark
        if (Math.random() > 0.5) {
            ctx.fillStyle = '#f1c40f';
            ctx.fillRect(38, -42, 4, 4);
        }

        // X mark
        ctx.strokeStyle = '#e74c3c';
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(-10, -10);
        ctx.lineTo(10, 10);
        ctx.moveTo(10, -10);
        ctx.lineTo(-10, 10);
        ctx.stroke();
    }
}

class FruitHalf {
    constructor(x, y, radius, color, innerColor, dir) {
        this.x = x;
        this.y = y;
        this.vx = 0;
        this.vy = 0;
        this.gravity = 0.4;
        this.rotation = 0;
        this.rotationSpeed = dir * 0.2;
        this.radius = radius;
        this.color = color;
        this.innerColor = innerColor;
        this.dir = dir;
        this.active = true;
    }

    update() {
        this.x += this.vx;
        this.y += this.vy;
        this.vy += this.gravity;
        this.rotation += this.rotationSpeed;

        if (this.y > window.innerHeight + 100) this.active = false;
    }

    draw(ctx) {
        ctx.save();
        ctx.translate(this.x, this.y);
        ctx.rotate(this.rotation);

        ctx.beginPath();
        ctx.arc(0, 0, this.radius, this.dir === 1 ? -Math.PI / 2 : Math.PI / 2, this.dir === 1 ? Math.PI / 2 : -Math.PI / 2);
        ctx.closePath();

        ctx.fillStyle = this.color;
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(0, -this.radius);
        ctx.lineTo(0, this.radius);
        ctx.strokeStyle = this.innerColor;
        ctx.lineWidth = 4;
        ctx.stroke();

        ctx.restore();
    }
}

class Particle {
    constructor(x, y, color) {
        this.x = x;
        this.y = y;
        this.vx = randomRange(-8, 8);
        this.vy = randomRange(-8, 8);
        this.life = 1.0;
        this.decay = randomRange(0.02, 0.05);
        this.color = color;
        this.size = randomRange(3, 8);
    }

    update() {
        this.x += this.vx;
        this.y += this.vy;
        this.vy += 0.15;
        this.life -= this.decay;
        this.size *= 0.95;
    }

    draw(ctx) {
        ctx.save();
        ctx.globalAlpha = this.life;
        ctx.fillStyle = this.color;
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }
}

class Game {
    constructor() {
        this.canvas = document.getElementById('game-canvas');
        this.ctx = this.canvas.getContext('2d');
        this.width = this.canvas.width = window.innerWidth;
        this.height = this.canvas.height = window.innerHeight;

        this.score = 0;
        this.lives = 3;
        this.bestScore = localStorage.getItem('fruitNinja_bestScore') || 0;
        this.state = 'INIT'; // INIT, MODE_SELECT, CALIBRATION, MENU, PLAYING, GAMEOVER

        // Entities
        this.blade = new Blade();
        this.fruits = [];
        this.fruitHalves = [];
        this.particles = [];

        // Input Management
        this.videoElement = document.getElementById('webcam');
        this.inputManager = new InputManager();
        this.handTracker = null;
        this.eyeTracker = null;

        // UI Elements
        this.gazeCursor = document.getElementById('gaze-cursor');
        this.modeIndicator = {
            icon: document.getElementById('mode-icon'),
            text: document.getElementById('mode-text')
        };

        this.ui = {
            startScreen: document.getElementById('start-screen'),
            modeSelectionScreen: document.getElementById('mode-selection-screen'),
            calibrationScreen: document.getElementById('calibration-screen'),
            gameOverScreen: document.getElementById('game-over-screen'),
            settingsPanel: document.getElementById('settings-panel'),
            score: document.getElementById('score'),
            bestScore: document.getElementById('best-score'),
            finalScore: document.getElementById('final-score'),
            loadingMsg: document.querySelector('.loading-msg')
        };

        this.ui.bestScore.innerText = this.bestScore;

        // Gesture Buttons
        this.gestureButtons = [];
        this.setupGestureButtons();

        // Settings
        this.dwellTime = 2000;
        this.setupSettings();

        // Calibration
        this.calibrationPoints = [];
        this.currentCalibrationPoint = 0;
        this.setupCalibration();

        window.addEventListener('resize', this.onResize.bind(this));

        this.init();
    }

    setupGestureButtons() {
        // Start button
        const startBtn = new GestureButton(document.getElementById('start-btn'), this.dwellTime);
        startBtn.onActivate = () => this.showModeSelection();
        this.gestureButtons.push(startBtn);

        // Mode selection buttons
        document.querySelectorAll('.mode-select-btn').forEach(btn => {
            const gestureBtn = new GestureButton(btn, this.dwellTime);
            gestureBtn.onActivate = () => {
                const mode = btn.getAttribute('data-mode');
                this.selectMode(mode);
            };
            this.gestureButtons.push(gestureBtn);
        });

        // Restart button
        const restartBtn = new GestureButton(document.getElementById('restart-btn'), this.dwellTime);
        restartBtn.onActivate = () => this.startGame();
        this.gestureButtons.push(restartBtn);

        // Change mode button
        const changeModeBtn = new GestureButton(document.getElementById('change-mode-btn'), this.dwellTime);
        changeModeBtn.onActivate = () => this.showModeSelection();
        this.gestureButtons.push(changeModeBtn);

        // Settings button
        const settingsBtn = new GestureButton(document.getElementById('settings-btn'), this.dwellTime);
        settingsBtn.onActivate = () => this.toggleSettings();
        this.gestureButtons.push(settingsBtn);

        // Close settings button
        const closeSettingsBtn = new GestureButton(document.getElementById('close-settings-btn'), this.dwellTime);
        closeSettingsBtn.onActivate = () => this.toggleSettings();
        this.gestureButtons.push(closeSettingsBtn);

        // Recalibrate button
        const recalibrateBtn = new GestureButton(document.getElementById('recalibrate-btn'), this.dwellTime);
        recalibrateBtn.onActivate = () => this.startCalibration();
        this.gestureButtons.push(recalibrateBtn);

        // Skip calibration button
        const skipCalibrationBtn = new GestureButton(document.getElementById('skip-calibration-btn'), this.dwellTime);
        skipCalibrationBtn.onActivate = () => this.skipCalibration();
        this.gestureButtons.push(skipCalibrationBtn);
    }

    setupSettings() {
        const eyeSensitivity = document.getElementById('eye-sensitivity');
        const handSensitivity = document.getElementById('hand-sensitivity');
        const dwellTimeSlider = document.getElementById('dwell-time');
        const smoothnessSlider = document.getElementById('eye-smoothness');
        const deadzoneSlider = document.getElementById('eye-deadzone');

        eyeSensitivity.addEventListener('input', (e) => {
            this.inputManager.sensitivity.eye = parseInt(e.target.value);
        });

        handSensitivity.addEventListener('input', (e) => {
            this.inputManager.sensitivity.hand = parseInt(e.target.value);
        });

        dwellTimeSlider.addEventListener('input', (e) => {
            this.dwellTime = parseInt(e.target.value) * 100;
            this.gestureButtons.forEach(btn => btn.dwellTime = this.dwellTime);
        });
        
        if (smoothnessSlider) {
            smoothnessSlider.addEventListener('input', (e) => {
                // Convert slider value (1-10) to smoothing factor (0.05-0.5)
                const smoothness = parseInt(e.target.value);
                const factor = 0.5 - (smoothness - 1) * 0.05; // Higher slider = smoother (lower factor)
                this.inputManager.setSmoothingFactor(factor);
            });
        }
        
        if (deadzoneSlider) {
            deadzoneSlider.addEventListener('input', (e) => {
                const deadzone = parseInt(e.target.value);
                this.inputManager.setDeadzone(deadzone);
            });
        }
    }

    setupCalibration() {
        this.calibrationPoints = Array.from(document.querySelectorAll('.calibration-point'));
        this.calibrationPoints.forEach((point, index) => {
            point.addEventListener('click', () => this.calibratePoint(index));
        });
    }

    async init() {
        try {
            // Initialize hand tracking
            this.handTracker = new HandTracker(this.videoElement, this.onHandResults.bind(this));
            await this.handTracker.start();

            // Initialize eye tracking
            this.eyeTracker = new EyeTracker(this.onGazeUpdate.bind(this));
            await this.eyeTracker.init();

            this.ui.loadingMsg.style.display = 'none';
            this.state = 'MENU';

        } catch (e) {
            console.error('Initialization error:', e);
            this.ui.loadingMsg.innerText = 'Tracking Error: ' + e.message;
        }

        this.loop();
    }

    onHandResults(results) {
        if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
            const landmarks = results.multiHandLandmarks[0];
            const indexTip = landmarks[8];

            const x = (1 - indexTip.x) * this.width;
            const y = indexTip.y * this.height;

            this.inputManager.updateHand(x, y);
        } else {
            this.inputManager.handDetected = false;
        }
    }

    onGazeUpdate(x, y) {
        this.inputManager.updateGaze(x, y);

        // Update gaze cursor position
        if (this.inputManager.mode === 'eye' || this.inputManager.mode === 'hybrid') {
            this.gazeCursor.style.left = x + 'px';
            this.gazeCursor.style.top = y + 'px';
            this.gazeCursor.style.display = 'block';
        } else {
            this.gazeCursor.style.display = 'none';
        }
    }

    showModeSelection() {
        this.state = 'MODE_SELECT';
        this.updateUI();
    }

    selectMode(mode) {
        this.inputManager.setMode(mode);
        this.updateModeIndicator();

        // If eye or hybrid mode, show calibration if not calibrated
        if ((mode === 'eye' || mode === 'hybrid') && !this.eyeTracker.isCalibrated) {
            this.startCalibration();
        } else {
            this.state = 'MENU';
            this.updateUI();
        }
    }

    updateModeIndicator() {
        const mode = this.inputManager.mode;
        const icons = {
            hand: '✋',
            eye: '👁️',
            hybrid: '👁️✋'
        };
        const texts = {
            hand: 'Hand',
            eye: 'Eye',
            hybrid: 'Hybrid'
        };

        this.modeIndicator.icon.innerText = icons[mode];
        this.modeIndicator.text.innerText = texts[mode];
    }

    startCalibration() {
        this.state = 'CALIBRATION';
        this.currentCalibrationPoint = 0;
        this.calibrationPoints.forEach(p => {
            p.classList.remove('completed', 'active');
        });
        this.calibrationPoints[0].classList.add('active');
        document.getElementById('calibration-current').innerText = '1';

        if (this.eyeTracker) {
            this.eyeTracker.clearCalibration();
        }

        this.updateUI();
    }

    calibratePoint(index) {
        if (index !== this.currentCalibrationPoint) return;

        this.calibrationPoints[index].classList.remove('active');
        this.calibrationPoints[index].classList.add('completed');

        this.currentCalibrationPoint++;

        if (this.currentCalibrationPoint < this.calibrationPoints.length) {
            this.calibrationPoints[this.currentCalibrationPoint].classList.add('active');
            document.getElementById('calibration-current').innerText = (this.currentCalibrationPoint + 1);
        } else {
            // Calibration complete
            this.eyeTracker.saveCalibration();
            this.state = 'MENU';
            this.updateUI();
        }
    }

    skipCalibration() {
        this.state = 'MENU';
        this.updateUI();
    }

    toggleSettings() {
        this.ui.settingsPanel.classList.toggle('active');
    }

    onResize() {
        this.width = this.canvas.width = window.innerWidth;
        this.height = this.canvas.height = window.innerHeight;
    }

    startGame() {
        this.state = 'PLAYING';
        this.score = 0;
        this.lives = 3;
        this.fruits = [];
        this.fruitHalves = [];
        this.particles = [];
        this.blade.clear();
        this.updateUI();

        if (this.spawnTimer) clearTimeout(this.spawnTimer);
        this.spawnFruit();
    }

    spawnFruit() {
        if (this.state !== 'PLAYING') return;

        const delay = Math.max(500, 2000 - (this.score * 10));
        const count = Math.random() > 0.8 ? 2 : 1;

        for (let i = 0; i < count; i++) {
            setTimeout(() => {
                if (this.state === 'PLAYING')
                    this.fruits.push(new Fruit(this.width, this.height));
            }, i * 200);
        }

        this.spawnTimer = setTimeout(() => this.spawnFruit(), delay);
    }

    gameOver() {
        this.state = 'GAMEOVER';
        if (this.score > this.bestScore) {
            this.bestScore = this.score;
            localStorage.setItem('fruitNinja_bestScore', this.bestScore);
        }
        this.updateUI();
        if (this.spawnTimer) clearTimeout(this.spawnTimer);
    }

    updateUI() {
        this.ui.score.innerText = this.score;
        this.ui.bestScore.innerText = this.bestScore;
        this.ui.finalScore.innerText = this.score;

        // Hide all screens
        this.ui.startScreen.classList.remove('active');
        this.ui.modeSelectionScreen.classList.remove('active');
        this.ui.calibrationScreen.classList.remove('active');
        this.ui.gameOverScreen.classList.remove('active');

        // Show current screen
        if (this.state === 'MENU') this.ui.startScreen.classList.add('active');
        if (this.state === 'MODE_SELECT') this.ui.modeSelectionScreen.classList.add('active');
        if (this.state === 'CALIBRATION') this.ui.calibrationScreen.classList.add('active');
        if (this.state === 'GAMEOVER') this.ui.gameOverScreen.classList.add('active');
    }

    updateGestureButtons() {
        const pos = this.inputManager.getCurrent();

        // Check if hovering over any gesture button
        let isHovering = false;
        this.gestureButtons.forEach(btn => {
            // Only check buttons that are currently visible/active in the UI
            // A button is inactive if its parent screen is not active
            const screen = btn.element.closest('.screen');
            if (screen && !screen.classList.contains('active')) {
                btn.reset();
                return;
            }

            if (btn.checkHover(pos.x, pos.y)) {
                isHovering = true;
            }
        });

        // Update gaze cursor style
        if (isHovering) {
            this.gazeCursor.classList.add('hovering');
        } else {
            this.gazeCursor.classList.remove('hovering');
        }
    }

    checkCollisions() {
        if (this.state !== 'PLAYING') return;

        const points = this.blade.points;
        if (points.length < 2) return;

        const p1 = points[points.length - 2];
        const p2 = points[points.length - 1];

        for (let i = this.fruits.length - 1; i >= 0; i--) {
            const fruit = this.fruits[i];

            if (fruit.sliced) continue;

            if (lineCircleCollision(p1, p2, fruit)) {
                this.sliceFruit(fruit, i);
            }
        }
    }

    sliceFruit(fruit, index) {
        fruit.sliced = true;

        if (fruit.type === 'bomb') {
            this.createParticles(fruit.x, fruit.y, '#555');
            this.gameOver();
            return;
        }

        this.fruitHalves.push(fruit.createHalf(1));
        this.fruitHalves.push(fruit.createHalf(-1));

        this.createParticles(fruit.x, fruit.y, fruit.innerColor);
        this.score += 10;
        this.updateUI();

        this.fruits.splice(index, 1);
    }

    createParticles(x, y, color) {
        for (let i = 0; i < 15; i++) {
            this.particles.push(new Particle(x, y, color));
        }
    }

    loop() {
        this.ctx.clearRect(0, 0, this.width, this.height);

        if (this.state === 'PLAYING') {
            // Get current input position
            const pos = this.inputManager.getCurrent();
            this.blade.update(pos.x, pos.y);

            // Update and draw fruits
            for (let i = this.fruits.length - 1; i >= 0; i--) {
                const f = this.fruits[i];
                f.update();
                f.draw(this.ctx);
                if (!f.active) {
                    this.fruits.splice(i, 1);
                }
            }

            // Update and draw halves
            for (let i = this.fruitHalves.length - 1; i >= 0; i--) {
                const fh = this.fruitHalves[i];
                fh.update();
                fh.draw(this.ctx);
                if (!fh.active) this.fruitHalves.splice(i, 1);
            }

            // Update and draw particles
            for (let i = this.particles.length - 1; i >= 0; i--) {
                const p = this.particles[i];
                p.update();
                p.draw(this.ctx);
                if (p.life <= 0) this.particles.splice(i, 1);
            }

            // Check collisions
            this.checkCollisions();
        }

        // Draw blade trail
        this.blade.draw(this.ctx);

        // Update gesture buttons
        this.updateGestureButtons();

        requestAnimationFrame(() => this.loop());
    }
}

// Start Game
window.onload = () => {
    const game = new Game();
};
