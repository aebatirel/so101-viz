"""A stand-in for the real arm and webcam, for testing a home-kit program's real path (`--backend raw`, `--camera
browser`) end to end with no hardware: test_plate_real.py uses it; other programs (a lid, a pot) can too.

What is fake, and what is not:
  - `scservo_sdk` (the Feetech servo SDK that rawarm.RawArm drives) is replaced by FakeSDK: six STS3215-like servos
    with the registers RawArm reads and writes (position, goal, torque switch, speed and acceleration caps, load,
    current, temperature, status, the gripper's torque cap, overload protection and P gain). Each register has its
    real width; a 1-byte read of a 2-byte register fails the test. A servo moves toward its goal only while its torque
    is on, at most `step_ticks` per goal write (~100 deg/s at 30 Hz); with torque off it stays where it is (no
    gravity). Everything above the SDK is the real code: RawArm's units, clip and calibration file, the executor,
    the planner, the program.
  - The gripper can be blocked by an object: `bus.jaw_stop_tick` (closing past it stops there, with a load reading
    while the goal is further in). `bus.on_grip` / `bus.on_release` are called when the jaws first close on it and
    when they open off it again; it is then left behind (jaw_stop_tick goes back to None).
  - The webcam: FakeBrowserTab posts JPEG frames to the real browsercam.BrowserCam server, as the Chrome tab does.
    `frame()` decides what is in view (a function of the scene's state).
  - The clock: FakeClock (no sleeping; the executor's 30 Hz loop runs as fast as it can).
  - The person: Script answers input() prompts in order; an answer that is an exception class is raised instead
    (KeyboardInterrupt for Ctrl-C, EOFError for Ctrl-D).
"""
import sys
import threading
import time
import types
import urllib.request

import cv2
import numpy as np

COMM_SUCCESS = 0
WIDTH = {21: 1, 34: 1, 36: 1, 40: 1, 41: 1, 42: 2, 46: 2, 48: 2, 56: 2, 60: 2, 63: 1, 65: 1, 69: 2}
NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
LEROBOT_GRIP = {34: 20, 36: 25, 48: 500, 21: 32}     # the gripper as LeRobot leaves it: protect, overload, cap, P


class FakeBus:
    def __init__(self, ticks, step_ticks=40):
        """ticks: {servo id: position} (ids 1..6, 6 = gripper)."""
        self.step = step_ticks
        self.reg = {}
        for i, t in ticks.items():
            self.reg[i] = {21: 32, 34: 20, 36: 25, 40: 0, 41: 0, 42: int(t), 46: 0, 48: 1000 if i != 6 else 500,
                           56: int(t), 60: 0, 63: 30, 65: 0, 69: 0}
        self.jaw_stop_tick = None          # an object between the jaws: the gripper cannot close past this
        self.blocked = False
        self.on_grip = self.on_release = None
        self.interrupt_after = None        # raise KeyboardInterrupt after this many more goal writes (Ctrl-C)
        self.sync_read_ok = True           # False: sync reads fail (a bus or SDK without them)
        self.floor = None                  # f({id: position}) -> True where the arm would go into something: it stays
        self.n_sync_reads = self.n_single_reads = 0
        self.writes = []                   # (id, address, value) of every single-register write
        self.n_goal_writes = 0
        self.open_ports = set()

    def torque_on(self, i):
        return self.reg[i][40] == 1

    def _move(self, i):
        r = self.reg[i]
        if not r[40]:
            return
        pos, goal = r[56], r[42]
        new = pos + int(np.clip(goal - pos, -self.step, self.step))
        if i == 6 and self.jaw_stop_tick is not None and pos >= self.jaw_stop_tick > new:
            new = self.jaw_stop_tick                     # closing onto the object
            if not self.blocked:
                self.blocked = True
                if self.on_grip:
                    self.on_grip()
        if i == 6 and self.blocked and new > self.jaw_stop_tick + 30:
            self.blocked = False                         # opened off it: the object stays behind
            self.jaw_stop_tick = None
            if self.on_release:
                self.on_release()
        r[56] = new
        if i == 6:
            squeeze = self.blocked and goal < new - 5
            r[60] = min(1000, 300 + 3 * (new - goal)) if squeeze else 0
            r[69] = 90 if squeeze else 5

    def write_goals(self, goals):
        self.n_goal_writes += 1
        for i, t in goals.items():
            self.reg[i][42] = t
        before = {i: self.reg[i][56] for i in self.reg}
        for i in self.reg:
            self._move(i)
        if self.floor is not None and self.floor({i: r[56] for i, r in self.reg.items()}):
            for i in self.reg:
                if i != 6:
                    self.reg[i][56] = before[i]
        if self.interrupt_after is not None:
            self.interrupt_after -= 1
            if self.interrupt_after <= 0:
                self.interrupt_after = None
                raise KeyboardInterrupt

    def read(self, i, addr, n):
        assert WIDTH[addr] == n, f'register {addr} is {WIDTH[addr]} bytes wide, read as {n}'
        self.n_single_reads += 1
        return self.reg[i][addr]

    def write(self, i, addr, v, n):
        assert WIDTH[addr] == n, f'register {addr} is {WIDTH[addr]} bytes wide, written as {n}'
        assert 0 <= v < 256 ** n, (addr, v)
        self.writes.append((i, addr, int(v)))
        self.reg[i][addr] = int(v)

    def gripper_regs(self):
        return {a: self.reg[6][a] for a in LEROBOT_GRIP}


def fake_sdk(bus):
    """A module that stands in for scservo_sdk (feetech-servo-sdk 1.0.0's names and return values)."""
    m = types.ModuleType('scservo_sdk')
    m.COMM_SUCCESS = COMM_SUCCESS

    class PortHandler:
        def __init__(self, name):
            self.name = name

        def openPort(self):
            bus.open_ports.add(self.name)
            return True

        def closePort(self):
            bus.open_ports.discard(self.name)

        def setBaudRate(self, b):
            assert b == 1_000_000
            return True

        def clearPort(self):
            pass

    class Packets:
        def read1ByteTxRx(self, ph, i, addr):
            return bus.read(i, addr, 1), COMM_SUCCESS, 0

        def read2ByteTxRx(self, ph, i, addr):
            return bus.read(i, addr, 2), COMM_SUCCESS, 0

        def write1ByteTxRx(self, ph, i, addr, v):
            bus.write(i, addr, v, 1)
            return COMM_SUCCESS, 0

        def write2ByteTxRx(self, ph, i, addr, v):
            bus.write(i, addr, v, 2)
            return COMM_SUCCESS, 0

    class GroupSyncWrite:
        def __init__(self, ph, pk, addr, n):
            assert (addr, n) == (42, 2), 'sync writes are goal positions'
            self.goals = {}

        def addParam(self, i, data):
            assert len(data) == 2 and all(0 <= b < 256 for b in data)
            self.goals[i] = data[0] | (data[1] << 8)
            return True

        def txPacket(self):
            bus.write_goals(self.goals)
            return COMM_SUCCESS

    class GroupSyncRead:
        def __init__(self, ph, pk, addr, n):
            assert WIDTH[addr] == n, f'register {addr} is {WIDTH[addr]} bytes wide, sync-read as {n}'
            self.addr, self.n, self.ids, self.data = addr, n, [], {}

        def addParam(self, i):
            self.ids.append(i)
            return True

        def txRxPacket(self):
            if not bus.sync_read_ok:
                self.data = {}
                return -3001                           # COMM_RX_TIMEOUT
            bus.n_sync_reads += 1
            self.data = {i: bus.reg[i][self.addr] for i in self.ids}
            return COMM_SUCCESS

        def isAvailable(self, i, addr, n):
            return i in self.data and addr == self.addr and n == self.n

        def getData(self, i, addr, n):
            return self.data.get(i, 0)

    m.PortHandler = PortHandler
    m.PacketHandler = lambda protocol_end: Packets()
    m.GroupSyncWrite = GroupSyncWrite
    m.GroupSyncRead = GroupSyncRead
    return m


def install(bus):
    """Put the fake SDK in place of scservo_sdk (RawArm imports it when it is made)."""
    sys.modules['scservo_sdk'] = fake_sdk(bus)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep_until(self, t):
        self.t = max(self.t, t)


class FakeBrowserTab:
    """Posts frame() as JPEG to BrowserCam's server every `every` s, like the "robot webcam" Chrome tab."""

    def __init__(self, port, frame, every=0.05):
        from home.browsercam import cam_key
        self.url, self.frame, self.every = f'http://127.0.0.1:{port}/frame', frame, every
        self.key = cam_key()                            # as the page served by BrowserCam has it
        self.running = True
        self.n = 0
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        while self.running:
            ok, jpg = cv2.imencode('.jpg', self.frame(), [cv2.IMWRITE_JPEG_QUALITY, 92])
            try:
                urllib.request.urlopen(urllib.request.Request(self.url, data=jpg.tobytes(), method='POST',
                                                              headers={'X-Cam-Key': self.key}), timeout=2).read()
                self.n += 1
            except Exception:
                pass                                    # the program has not started its server yet, or closed it
            time.sleep(self.every)

    def stop(self):
        self.running = False
        self.thread.join(2)


class Script:
    """Answers input() prompts in order; records the prompts."""

    def __init__(self, answers, on_prompt=None):
        self.answers, self.prompts, self.on_prompt = list(answers), [], on_prompt

    def __call__(self, prompt=''):
        self.prompts.append(prompt)
        if self.on_prompt:
            self.on_prompt(prompt)
        if not self.answers:
            raise AssertionError(f'unexpected prompt: {prompt!r}')
        a = self.answers.pop(0)
        if isinstance(a, type) and issubclass(a, BaseException):
            raise a
        return a


def free_port():
    import socket
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def hsv_bgr(h, s, v):
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])
