import RobotWindow from 'https://cyberbotics.com/wwi/R2025a/RobotWindow.js';

window.robotWindow = new RobotWindow();
window.robotWindow.setTitle('Mavic Inspection Telemetry');

// ---------------------------------------------------------
// MQTT configuration
// ---------------------------------------------------------

const MQTT_HOST = '127.0.0.1';
const MQTT_PORT = 9001;
const MQTT_PATH = '/mqtt';

const DEVICE_ID = 'mavic01';

const COMMAND_TOPIC = `drone/${DEVICE_ID}/command`;

const TELEMETRY_TOPIC = `drone/${DEVICE_ID}/telemetry`;

let mqttConnected = false;
let packetNumber = 0;

const mqttClientId = `dashboard-${DEVICE_ID}-${Math.floor(Math.random() * 1000000)}`;

const mqttClient = new Paho.Client(
    MQTT_HOST,
    MQTT_PORT,
    MQTT_PATH,
    mqttClientId,
);

mqttClient.onConnectionLost = function (response) {
    mqttConnected = false;

    console.error('MQTT connection lost:', response.errorMessage);
};

mqttClient.onMessageArrived = function (message) {
    if (message.destinationName !== TELEMETRY_TOPIC) {
        return;
    }

    console.log(
        'MQTT telemetry received:',
        message.payloadString.length,
        'bytes',
    );

    try {
        // Reuse the dashboard's existing telemetry handler.
        window.robotWindow.receive(message.payloadString, null);
    } catch (error) {
        console.error('Invalid MQTT telemetry:', error);
    }
};

function connectMqtt() {
    console.log(
        `Connecting to MQTT at ws://${MQTT_HOST}:${MQTT_PORT}${MQTT_PATH}`,
    );

    mqttClient.connect({
        useSSL: false,
        timeout: 5,
        reconnect: true,

        onSuccess: function () {
            mqttConnected = true;

            mqttClient.subscribe(TELEMETRY_TOPIC, {
                qos: 0,

                onSuccess: function () {
                    console.log('Subscribed to:', TELEMETRY_TOPIC);
                },

                onFailure: function (error) {
                    console.error(
                        'Telemetry subscription failed:',
                        error.errorMessage,
                    );
                },
            });

            console.log('MQTT connected successfully');
        },
    });
}

function publishMqttCommand(payload) {
    if (!mqttConnected) {
        console.error(
            'Command not sent because MQTT is disconnected:',
            payload,
        );
        return false;
    }

    packetNumber += 1;

    const packet = {
        device_id: DEVICE_ID,
        packet_number: packetNumber,
        timestamp: Date.now(),
        ...payload,
    };

    const mqttMessage = new Paho.Message(JSON.stringify(packet));

    mqttMessage.destinationName = COMMAND_TOPIC;
    mqttMessage.qos = 1;
    mqttMessage.retained = false;

    mqttClient.send(mqttMessage);

    console.log('MQTT command sent:', COMMAND_TOPIC, packet);

    return true;
}

const pathHistory = [];
let homePos = null;
let isPoweredOn = true;

function formatDist(val) {
    return val === null || val > 50 ? '∞ m' : `${val.toFixed(2)} m`;
}

window.clearPath = function () {
    pathHistory.length = 0;
};

window.togglePower = function () {
    if (isPoweredOn) {
        window.sendCommand('POWER_OFF');
    } else {
        window.sendCommand('POWER_ON');
    }
};

function drawFlightMap(data) {
    const canvas = document.getElementById('flight-map');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;

    // Record home on first packet
    if (!homePos) {
        homePos = { x: data.x, y: data.y };
    }

    // Add point if drone moved at least 5 cm
    const last = pathHistory[pathHistory.length - 1];
    if (!last || Math.hypot(data.x - last.x, data.y - last.y) > 0.05) {
        pathHistory.push({ x: data.x, y: data.y });
    }

    // Auto-scaling bounds with padding
    let minX = homePos.x - 3,
        maxX = homePos.x + 3;
    let minY = homePos.y - 3,
        maxY = homePos.y + 3;

    for (const pt of pathHistory) {
        if (pt.x - 2 < minX) minX = pt.x - 2;
        if (pt.x + 2 > maxX) maxX = pt.x + 2;
        if (pt.y - 2 < minY) minY = pt.y - 2;
        if (pt.y + 2 > maxY) maxY = pt.y + 2;
    }

    const spanX = maxX - minX;
    const spanY = maxY - minY;
    const scale = Math.min((w - 40) / spanX, (h - 40) / spanY);

    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;

    const toCanvas = (wx, wy) => ({
        cx: w / 2 + (wx - centerX) * scale,
        cy: h / 2 - (wy - centerY) * scale,
    });

    ctx.clearRect(0, 0, w, h);

    // Draw 1-meter grid lines
    ctx.strokeStyle = '#22222a';
    ctx.lineWidth = 1;
    for (let gx = Math.floor(minX); gx <= Math.ceil(maxX); gx++) {
        const { cx } = toCanvas(gx, 0);
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, h);
        ctx.stroke();
    }
    for (let gy = Math.floor(minY); gy <= Math.ceil(maxY); gy++) {
        const { cy } = toCanvas(0, gy);
        ctx.beginPath();
        ctx.moveTo(0, cy);
        ctx.lineTo(w, cy);
        ctx.stroke();
    }

    // Draw flight path trail
    if (pathHistory.length > 1) {
        ctx.strokeStyle = 'rgba(0, 188, 212, 0.65)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        pathHistory.forEach((pt, idx) => {
            const { cx, cy } = toCanvas(pt.x, pt.y);
            if (idx === 0) ctx.moveTo(cx, cy);
            else ctx.lineTo(cx, cy);
        });
        ctx.stroke();
    }

    // Draw Home marker
    const homeC = toCanvas(homePos.x, homePos.y);
    ctx.fillStyle = '#16a34a';
    ctx.beginPath();
    ctx.arc(homeC.cx, homeC.cy, 5, 0, Math.PI * 2);
    ctx.fill();

    // Draw LiDAR hits (Front, Left, Right sectors)
    const droneC = toCanvas(data.x, data.y);
    const rays = [
        { dist: data.front, angleOffset: 0 },
        { dist: data.left, angleOffset: Math.PI / 2 },
        { dist: data.right, angleOffset: -Math.PI / 2 },
    ];

    rays.forEach((ray) => {
        if (ray.dist !== null && ray.dist < 10.0) {
            const worldAngle = data.yaw + ray.angleOffset;
            const hitX = data.x + ray.dist * Math.cos(worldAngle);
            const hitY = data.y + ray.dist * Math.sin(worldAngle);
            const hitC = toCanvas(hitX, hitY);

            ctx.strokeStyle = 'rgba(255, 82, 82, 0.35)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(droneC.cx, droneC.cy);
            ctx.lineTo(hitC.cx, hitC.cy);
            ctx.stroke();

            ctx.fillStyle = '#ff5252';
            ctx.beginPath();
            ctx.arc(hitC.cx, hitC.cy, 3, 0, Math.PI * 2);
            ctx.fill();
        }
    });

    // Draw Drone triangle oriented by yaw
    ctx.save();
    ctx.translate(droneC.cx, droneC.cy);
    ctx.rotate(-data.yaw);
    ctx.fillStyle = '#00bcd4';
    ctx.beginPath();
    ctx.moveTo(9, 0);
    ctx.lineTo(-6, -5);
    ctx.lineTo(-3, 0);
    ctx.lineTo(-6, 5);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
}

window.robotWindow.receive = function (message, robot) {
    if (!message.startsWith('{')) return;
    const data = JSON.parse(message);

    // State Badge & Power Button Sync
    const badge = document.getElementById('state-badge');
    const powerBtn = document.getElementById('power-btn');
    badge.textContent = data.mode;

    isPoweredOn = data.mode !== 'DISARMED' && data.mode !== 'LANDING';
    if (data.mode === 'LANDING') {
        badge.className = 'badge badge-landing';
        powerBtn.textContent = 'Landing... (Click to Abort & Take Off)';
        powerBtn.className = 'btn btn-warn';
    } else if (isPoweredOn) {
        badge.className = 'badge';
        powerBtn.textContent = 'Drone Power: ON (Click to Land & Turn OFF)';
        powerBtn.className = 'btn btn-power-on';
    } else {
        badge.className = 'badge badge-disarmed';
        powerBtn.textContent = 'Drone Power: OFF (Click to Take Off)';
        powerBtn.className = 'btn btn-power-off';
    }

    // Flight & Lap Status
    document.getElementById('lap-count').textContent = data.lap;
    document.getElementById('pos-xy').textContent =
        `${data.x.toFixed(2)}, ${data.y.toFixed(2)} m`;
    document.getElementById('altitude').textContent =
        `${data.alt.toFixed(2)} / ${data.target_alt.toFixed(1)} m`;
    document.getElementById('yaw').textContent =
        `${((data.yaw * 180) / Math.PI).toFixed(1)}°`;

    // Sync altitude slider when lap completion auto-increments target_altitude
    const altSlider = document.getElementById('alt-slider');
    if (document.activeElement !== altSlider) {
        altSlider.value = data.target_alt;
        document.getElementById('alt-val').textContent =
            data.target_alt.toFixed(1);
    }

    // LiDAR Sectors
    document.getElementById('lidar-front').textContent = formatDist(data.front);
    document.getElementById('lidar-left').textContent = formatDist(data.left);
    document.getElementById('lidar-right').textContent = formatDist(data.right);

    // YOLOE Detection
    const yoloeStatus = document.getElementById('yoloe-status');
    yoloeStatus.textContent = data.yoloe_detected ? 'YES' : 'NO';
    yoloeStatus.className = data.yoloe_detected ? 'status-on' : 'status-off';
    document.getElementById('yoloe-conf').textContent =
        `${(data.yoloe_conf * 100).toFixed(0)}%`;
    document.getElementById('yoloe-cov-text').textContent =
        `${(data.yoloe_cov * 100).toFixed(1)}%`;
    document.getElementById('bar-coverage').style.width =
        `${Math.min(100, data.yoloe_cov * 100)}%`;

    // Update 2D Flight Map
    drawFlightMap(data);
    // Update Live Camera Feed
    if (data.image) {
        const imgEl = document.getElementById('camera-feed');
        imgEl.src = 'data:image/jpeg;base64,' + data.image;
        document.getElementById('cam-status').textContent = 'LIVE (10 FPS)';
    }
};

window.sendCommand = function (cmd) {
    publishMqttCommand({
        command: cmd,
    });
};

window.updateAltitude = function (val) {
    const altitude = parseFloat(val);

    document.getElementById('alt-val').textContent = altitude.toFixed(1);

    publishMqttCommand({
        target_altitude: altitude,
    });
};

let moveInterval = null;

window.startMove = function (roll, pitch, yaw) {
    window.stopMove(false); // Clear any existing interval without sending zero yet

    const sendMovePacket = () => {
        publishMqttCommand({
            command: 'MOVE',
            roll: roll,
            pitch: pitch,
            yaw: yaw,
        });
    };

    sendMovePacket();
    // Send every 150ms while held to keep controller timeout alive
    moveInterval = setInterval(sendMovePacket, 150);
};

window.stopMove = function (sendZero = true) {
    if (moveInterval) {
        clearInterval(moveInterval);
        moveInterval = null;
    }
    if (sendZero) {
        publishMqttCommand({
            command: 'MOVE',
            roll: 0.0,
            pitch: 0.0,
            yaw: 0.0,
        });
    }
};

window.nudgeAltitude = function (delta) {
    publishMqttCommand({
        command: 'MOVE',
        roll: 0.0,
        pitch: 0.0,
        yaw: 0.0,
        alt_delta: delta,
    });
};

// Optional Keyboard Support (WASD + Q/E Yaw + R/F Altitude)
const activeKeys = new Set();

function updateKeyboardMove() {
    let roll = 0.0;
    let pitch = 0.0;
    let yaw = 0.0;

    if (activeKeys.has('KeyW') || activeKeys.has('ArrowUp')) pitch -= 0.5;
    if (activeKeys.has('KeyS') || activeKeys.has('ArrowDown')) pitch += 0.5;
    if (activeKeys.has('KeyA') || activeKeys.has('ArrowLeft')) roll -= 0.5;
    if (activeKeys.has('KeyD') || activeKeys.has('ArrowRight')) roll += 0.5;
    if (activeKeys.has('KeyQ')) yaw += 0.35;
    if (activeKeys.has('KeyE')) yaw -= 0.35;

    if (roll !== 0 || pitch !== 0 || yaw !== 0) {
        window.startMove(roll, pitch, yaw);
    } else {
        window.stopMove(true);
    }
}

window.addEventListener('keydown', (e) => {
    if (e.repeat) return;
    if (e.code === 'KeyR') {
        window.nudgeAltitude(0.5);
        return;
    }
    if (e.code === 'KeyF') {
        window.nudgeAltitude(-0.5);
        return;
    }
    const moveKeys = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];
    if (moveKeys.includes(e.code)) {
        activeKeys.add(e.code);
        updateKeyboardMove();
    }
});

window.addEventListener('keyup', (e) => {
    if (activeKeys.has(e.code)) {
        activeKeys.delete(e.code);
        updateKeyboardMove();
    }
});


connectMqtt();
