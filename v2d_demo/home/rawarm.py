"""The arm straight over the servo bus (Feetech STS3215), with LeRobot's units and calibration file, as an
alternative to LeRobot's SO101Follower (`--backend raw`).

Why: LeRobot's connect() switches the motors off and on again while it configures them (an arm that is not resting
on its stops drops), and its disconnect switches them off (an arm stopped mid-air falls). This backend never
switches torque off by itself: torque goes on with each goal set to where the joint already is, so nothing lurches,
and the arm keeps holding when the program ends. Call release() to let it go limp.

Same interface as rig.RealArm (connect, read, send, torque, disconnect) and the same safety clip as LeRobot's
max_relative_target: no command moves a joint more than `max_step` away from where it is. On top of that, each
servo's own speed and acceleration limits are set as a backstop.

Gripper force: LeRobot caps the gripper at 50 % of its torque (Max_Torque_Limit) and sets its overload protection
to 25 % for 2 s, after which the servo drops to a 20 % "protective" torque; squeezing anything trips it. For
carrying, firm_grip(True) raises the cap to 85 % (Torque_Limit, a RAM copy of the cap: nothing in the servo's
memory changes, and a power cycle restores it) and the protection to 95 % / 80 %; firm_grip(False) puts the
previous values back. The current stays under LeRobot's 1.6 A protection.
The cap alone does not squeeze harder: the jaws stop on the wall about 55 ticks short of their (fully closed)
target, and the position loop's P gain (32 on this arm) turns that into about 45 % torque. So firm_grip also
doubles the gripper's P to 64 while carrying (like the cap, until firm_grip(False) or a power cycle).
"""
import json
import os
import time

MOTORS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
CAL = os.path.expanduser('~/.cache/huggingface/lerobot/calibration/robots/so_follower/{}.json')
A_TORQUE, A_ACC, A_GOAL, A_VEL, A_POS, A_LOAD, A_STATUS, A_CURRENT, A_TEMP = 40, 41, 42, 46, 56, 60, 65, 69, 63
A_PROTECT_TORQUE, A_OVERLOAD_TORQUE, A_TORQUE_LIMIT, A_P_GAIN = 34, 36, 48, 21
A_D_GAIN, A_I_GAIN = 22, 23
# per-servo Goal_Velocity (ticks/s) and Acceleration (x100 ticks/s^2) backstops
CAPS = dict(shoulder_pan=(1000, 25), shoulder_lift=(1000, 28), elbow_flex=(1200, 32), wrist_flex=(1700, 52),
            wrist_roll=(1700, 52), gripper=(2200, 90))
MARGIN_DEG = 3.0                       # arm joints stay this far inside their calibrated range
FIRM = dict(protect=80, overload=95, torque_limit=850, p_gain=64)     # %, %, 0.1 %, P


class RawArm:
    def __init__(self, port, robot_id, max_step_deg=8.0):
        import scservo_sdk as scs
        self.scs = scs
        self.port_name, self.max_step = port, max_step_deg
        self.cal = json.load(open(CAL.format(robot_id)))
        self.ids = {m: self.cal[m]['id'] for m in MOTORS}
        self.ph = self.pk = None
        self.last = None
        self.grip_saved = None
        self.gsr, self.sync_ok, self.sync_fails = None, True, 0     # the sync read of the six positions

    # ---------- units (LeRobot: degrees with 0 at the middle of the calibrated range; gripper 0..100) ----------
    def to_units(self, m, t):
        c = self.cal[m]
        if m == 'gripper':
            return (t - c['range_min']) / (c['range_max'] - c['range_min']) * 100
        return (t - (c['range_min'] + c['range_max']) / 2) * 360 / 4095

    def to_ticks(self, m, v):
        c = self.cal[m]
        if m == 'gripper':
            return int(round(c['range_min'] + v / 100 * (c['range_max'] - c['range_min'])))
        return int(round(v * 4095 / 360 + (c['range_min'] + c['range_max']) / 2))

    def clamp(self, m, v):
        c = self.cal[m]
        if m == 'gripper':
            return min(100.0, max(0.0, v))
        half = (c['range_max'] - c['range_min']) * 360 / 4095 / 2
        return min(half - MARGIN_DEG, max(-half + MARGIN_DEG, v))

    # ---------- bus ----------
    def _read(self, m, addr, n=2):
        for _ in range(5):
            self.ph.clearPort()
            try:
                f = self.pk.read2ByteTxRx if n == 2 else self.pk.read1ByteTxRx
                v, res, _ = f(self.ph, self.ids[m], addr)
            except IndexError:                      # the SDK indexes a short reply before checking it
                res = None
            if res == self.scs.COMM_SUCCESS:
                return v
            time.sleep(0.005)
        raise RuntimeError(f'{m} (id {self.ids[m]}) is not answering')

    def _write(self, m, addr, v, n=1):
        f = self.pk.write1ByteTxRx if n == 1 else self.pk.write2ByteTxRx
        for _ in range(3):
            res, _ = f(self.ph, self.ids[m], addr, int(v))
            if res == self.scs.COMM_SUCCESS:
                return
            time.sleep(0.005)
        raise RuntimeError(f'cannot write register {addr} of {m}')

    def connect(self, hold=True):
        """Open the bus; with hold, switch torque on (goals set to the present positions first)."""
        self.ph = self.scs.PortHandler(self.port_name)
        self.pk = self.scs.PacketHandler(0)
        if not self.ph.openPort():
            raise RuntimeError(f'cannot open {self.port_name}')
        self.ph.setBaudRate(1_000_000)
        self.gsr = None
        self.grip_saved = (self._read('gripper', A_PROTECT_TORQUE, 1), self._read('gripper', A_OVERLOAD_TORQUE, 1),
                           self._read('gripper', A_TORQUE_LIMIT, 2), self._read('gripper', A_P_GAIN, 1))
        if self.grip_saved[0] >= 50 or self.grip_saved[2] > 500 or self.grip_saved[3] > 32:
            self.grip_saved = (20, 25, 500, 32)                    # left firm by a run that crashed: LeRobot's values
        if hold:
            self.torque(True)

    def _sync_read_pos(self):
        """The six positions in one bus transaction (a sync read: one request, six replies), instead of six
        request-and-reply round trips: the control loop ran at 6 ticks a second reading them one at a time. None if
        it fails; after 3 failed reads in a row this bus is read one servo at a time from then on."""
        if self.gsr is None:
            self.gsr = self.scs.GroupSyncRead(self.ph, self.pk, A_POS, 2)
            for m in MOTORS:
                self.gsr.addParam(self.ids[m])
        for _ in range(2):
            self.ph.clearPort()
            try:
                ok = self.gsr.txRxPacket() == self.scs.COMM_SUCCESS and \
                    all(self.gsr.isAvailable(self.ids[m], A_POS, 2) for m in MOTORS)
            except IndexError:                      # a short reply (the SDK indexes before it checks)
                ok = False
            if ok:
                self.sync_fails = 0
                return {m: self.gsr.getData(self.ids[m], A_POS, 2) for m in MOTORS}
        self.sync_fails += 1
        if self.sync_fails >= 3:
            self.sync_ok = False
        return None

    def read(self):
        t = self._sync_read_pos() if self.sync_ok else None
        if t is None:
            t = {m: self._read(m, A_POS) for m in MOTORS}
        self.last = (time.monotonic(), t)
        return {f'{m}.pos': float(self.to_units(m, t[m])) for m in MOTORS}

    def send(self, action):
        """Goal positions in LeRobot units, clipped to max_step from the present position. Returns what was sent."""
        if self.last is None or time.monotonic() - self.last[0] > 0.2:
            self.read()
        now = {m: self.to_units(m, t) for m, t in self.last[1].items()}
        gsw = self.scs.GroupSyncWrite(self.ph, self.pk, A_GOAL, 2)
        sent = {}
        for key, v in action.items():
            m = key.removesuffix('.pos')
            v = self.clamp(m, min(now[m] + self.max_step, max(now[m] - self.max_step, float(v))))
            t = self.to_ticks(m, v)
            gsw.addParam(self.ids[m], [t & 0xFF, (t >> 8) & 0xFF])
            sent[key] = v
        gsw.txPacket()
        return sent

    def torque(self, on):
        if not on:
            for m in MOTORS:
                self._write(m, A_TORQUE, 0)
            return
        for m in MOTORS:
            self._write(m, A_VEL, CAPS[m][0], 2)
            self._write(m, A_ACC, CAPS[m][1])
            if self._read(m, A_TORQUE, 1) == 0:     # goal := present before switching on: no lurch
                self._write(m, A_GOAL, self._read(m, A_POS), 2)
                self._write(m, A_TORQUE, 1)

    def release(self):
        """Motors off: the arm goes limp (only do this when it rests on its stops)."""
        self.firm_grip(False)
        self.torque(False)

    def firm_grip(self, on, p_gain=None):
        """on: raise the gripper's overload protection and torque cap (and its P gain to FIRM's, or p_gain) for a
        squeeze; off: put back the values saved at connect."""
        p, o, tl, kp = (FIRM['protect'], FIRM['overload'], FIRM['torque_limit'],
                        FIRM['p_gain'] if p_gain is None else int(p_gain)) if on else self.grip_saved
        if not on:
            self._write('gripper', A_P_GAIN, kp)                   # softer and capped first, then the protection
            self._write('gripper', A_TORQUE_LIMIT, tl, 2)
        self._write('gripper', A_OVERLOAD_TORQUE, o)
        self._write('gripper', A_PROTECT_TORQUE, p)
        if on:
            self._write('gripper', A_TORQUE_LIMIT, tl, 2)
            self._write('gripper', A_P_GAIN, kp)
        return dict(cap_pct=self._read('gripper', A_TORQUE_LIMIT, 2) / 10, p_gain=self._read('gripper', A_P_GAIN, 1))

    def arm_gains(self, p=None, d=None, i=None):
        """The position-loop gains (P, D, I) of the five arm joints (not the gripper: firm_grip handles its P).
        With values given, writes them first (RAM: back to the servo's stored values at the next power cycle).
        LeRobot's follower writes P 16, I 0, D 32 at connect "to avoid shakiness"; the servos' own default is P 32.
        Returns {joint: (P, D, I)} as read back."""
        for m in MOTORS[:5]:
            for addr, v in ((A_P_GAIN, p), (A_D_GAIN, d), (A_I_GAIN, i)):
                if v is not None:
                    self._write(m, addr, int(v))
        return {m: (self._read(m, A_P_GAIN, 1), self._read(m, A_D_GAIN, 1), self._read(m, A_I_GAIN, 1))
                for m in MOTORS[:5]}

    def gripper(self):
        """Gripper state: position (%), load (% of max, + closing), current (mA), temperature, overload flag."""
        load = self._read('gripper', A_LOAD)
        load = (-1 if load & 1024 else 1) * (load & 1023) / 10
        return dict(pct=self.to_units('gripper', self._read('gripper', A_POS)), load=load,
                    current_ma=self._read('gripper', A_CURRENT) * 6.5, temp_c=self._read('gripper', A_TEMP, 1),
                    overload=bool(self._read('gripper', A_STATUS, 1) & 32))

    def disconnect(self):
        """Close the port. Torque stays as it is (a held arm keeps holding); the gripper's protection goes back."""
        if self.ph is not None:
            try:
                if getattr(self, 'keep_gains', None):            # a run with --arm-p: the gains as they were
                    self.arm_gains(*self.keep_gains)
                self.firm_grip(False)
            finally:
                self.ph.closePort()
                self.ph = None
