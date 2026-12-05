# ============================================================
# NEUROBOT - EEG ROBOT CONTROL SIMULATOR
# ============================================================

import tkinter as tk
import json
import os
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

COMMAND_FILE = PROJECT_ROOT / "robot_command.json"

WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 850

CANVAS_WIDTH = 1000
CANVAS_HEIGHT = 320

ROBOT_START_X = 500
ROBOT_Y = 210

LEFT_LIMIT = 100
RIGHT_LIMIT = 900

POLL_INTERVAL = 300

MOVE_DISTANCE = 140
ANIMATION_STEP = 10


# ============================================================
# ROBOT SIMULATOR
# ============================================================

class RobotSimulator:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "NeuroBot | EEG Robot Control"
        )

        self.root.geometry(
            f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}"
        )

        self.root.minsize(
            1000,
            750
        )

        self.root.configure(
            bg="#0B1220"
        )


        # ----------------------------------------------------
        # ROBOT STATE
        # ----------------------------------------------------

        self.robot_x = ROBOT_START_X

        self.robot_y = ROBOT_Y

        self.current_command = "NONE"

        self.last_command_mtime = 0

        self.is_moving = False


        # ----------------------------------------------------
        # MAIN CONTAINER
        # ----------------------------------------------------

        self.main_frame = tk.Frame(
            self.root,
            bg="#0B1220"
        )

        self.main_frame.pack(
            fill="both",
            expand=True,
            padx=28,
            pady=20
        )


        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        header = tk.Frame(
            self.main_frame,
            bg="#0B1220"
        )

        header.pack(
            fill="x",
            pady=(0, 18)
        )


        title_frame = tk.Frame(
            header,
            bg="#0B1220"
        )

        title_frame.pack(
            side="left"
        )


        title = tk.Label(
            title_frame,
            text="NEUROBOT",
            font=("Segoe UI", 30, "bold"),
            fg="#FFFFFF",
            bg="#0B1220"
        )

        title.pack(
            side="left"
        )


        subtitle = tk.Label(
            title_frame,
            text="   EEG → AI → ROBOT CONTROL",
            font=("Segoe UI", 12),
            fg="#8FA3BF",
            bg="#0B1220"
        )

        subtitle.pack(
            side="left",
            pady=(8, 0)
        )


        self.system_status = tk.Label(
            header,
            text="● SYSTEM READY",
            font=("Segoe UI", 12, "bold"),
            fg="#22C55E",
            bg="#0B1220"
        )

        self.system_status.pack(
            side="right",
            pady=10
        )


        # ----------------------------------------------------
        # INFORMATION CARDS
        # ----------------------------------------------------

        cards_frame = tk.Frame(
            self.main_frame,
            bg="#0B1220"
        )

        cards_frame.pack(
            fill="x",
            pady=(0, 20)
        )


        self.prediction_label = self.create_card(
            cards_frame,
            "EEG PREDICTION"
        )

        self.confidence_label = self.create_card(
            cards_frame,
            "CONFIDENCE"
        )

        self.decision_label = self.create_card(
            cards_frame,
            "AI DECISION"
        )

        self.command_label = self.create_card(
            cards_frame,
            "ROBOT COMMAND"
        )


        # ----------------------------------------------------
        # ROBOT SIMULATION CONTAINER
        # ----------------------------------------------------

        simulation_frame = tk.Frame(
            self.main_frame,
            bg="#1A2638",
            highlightthickness=1,
            highlightbackground="#2D3C55"
        )

        simulation_frame.pack(
            fill="both",
            expand=True
        )


        simulation_title = tk.Label(
            simulation_frame,
            text="ROBOT SIMULATION",
            font=("Segoe UI", 14, "bold"),
            fg="#D9E4F2",
            bg="#1A2638"
        )

        simulation_title.pack(
            anchor="w",
            padx=22,
            pady=(18, 12)
        )


        # ----------------------------------------------------
        # CANVAS
        # ----------------------------------------------------

        canvas_container = tk.Frame(
            simulation_frame,
            bg="#101827"
        )

        canvas_container.pack(
            padx=18,
            pady=(0, 18),
            fill="both",
            expand=True
        )


        self.canvas = tk.Canvas(
            canvas_container,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg="#101827",
            highlightthickness=0
        )

        self.canvas.pack(
            fill="both",
            expand=True
        )


        # ----------------------------------------------------
        # FLOOR
        # ----------------------------------------------------

        self.floor_y = 265

        self.canvas.create_line(
            40,
            self.floor_y,
            CANVAS_WIDTH - 40,
            self.floor_y,
            fill="#51647E",
            width=3
        )


        # ----------------------------------------------------
        # DIRECTION LABELS
        # ----------------------------------------------------

        self.canvas.create_text(
            50,
            self.floor_y + 30,
            text="← LEFT",
            anchor="w",
            font=("Segoe UI", 12, "bold"),
            fill="#AFC0D5"
        )


        self.canvas.create_text(
            CANVAS_WIDTH - 50,
            self.floor_y + 30,
            text="RIGHT →",
            anchor="e",
            font=("Segoe UI", 12, "bold"),
            fill="#AFC0D5"
        )


        # ----------------------------------------------------
        # ROBOT
        # ----------------------------------------------------

        self.robot_parts = []

        self.draw_robot(
            self.robot_x,
            self.robot_y
        )


        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        self.robot_status = tk.Label(
            self.main_frame,
            text="WAITING FOR EEG DECISION",
            font=("Segoe UI", 19, "bold"),
            fg="#D9E4F2",
            bg="#0B1220"
        )

        self.robot_status.pack(
            pady=(18, 5)
        )


        self.robot_detail = tk.Label(
            self.main_frame,
            text="Robot is ready to receive commands from the AI decision layer.",
            font=("Segoe UI", 10),
            fg="#71849E",
            bg="#0B1220"
        )

        self.robot_detail.pack(
            pady=(0, 10)
        )


        # ----------------------------------------------------
        # START COMMAND MONITOR
        # ----------------------------------------------------

        self.check_command_file()


    # ========================================================
    # CREATE INFORMATION CARD
    # ========================================================

    def create_card(
        self,
        parent,
        title
    ):

        card = tk.Frame(
            parent,
            bg="#1A2638",
            height=100
        )

        card.pack(
            side="left",
            fill="both",
            expand=True,
            padx=5
        )

        card.pack_propagate(False)


        title_label = tk.Label(
            card,
            text=title,
            font=("Segoe UI", 10, "bold"),
            fg="#8FA3BF",
            bg="#1A2638"
        )

        title_label.pack(
            anchor="w",
            padx=18,
            pady=(15, 5)
        )


        value_label = tk.Label(
            card,
            text="---",
            font=("Segoe UI", 20, "bold"),
            fg="#FFFFFF",
            bg="#1A2638"
        )

        value_label.pack(
            anchor="w",
            padx=18
        )

        return value_label


    # ========================================================
    # DRAW ROBOT
    # ========================================================

    def draw_robot(
        self,
        x,
        y
    ):

        # Remove previous robot
        for part in self.robot_parts:

            self.canvas.delete(part)

        self.robot_parts = []


        # ----------------------------------------------------
        # Shadow
        # ----------------------------------------------------

        shadow = self.canvas.create_oval(
            x - 55,
            y + 70,
            x + 55,
            y + 90,
            fill="#050A12",
            outline=""
        )

        self.robot_parts.append(
            shadow
        )


        # ----------------------------------------------------
        # Legs
        # ----------------------------------------------------

        left_leg = self.canvas.create_line(
            x - 25,
            y + 35,
            x - 30,
            y + 70,
            fill="#B7C5D8",
            width=8
        )

        right_leg = self.canvas.create_line(
            x + 25,
            y + 35,
            x + 30,
            y + 70,
            fill="#B7C5D8",
            width=8
        )

        self.robot_parts.extend([
            left_leg,
            right_leg
        ])


        # ----------------------------------------------------
        # Body
        # ----------------------------------------------------

        body = self.canvas.create_rectangle(
            x - 45,
            y - 5,
            x + 45,
            y + 45,
            fill="#66768C",
            outline="#D5E1EF",
            width=2
        )

        self.robot_parts.append(
            body
        )


        # ----------------------------------------------------
        # Arms
        # ----------------------------------------------------

        left_arm = self.canvas.create_line(
            x - 45,
            y + 5,
            x - 80,
            y + 40,
            fill="#B7C5D8",
            width=8
        )

        right_arm = self.canvas.create_line(
            x + 45,
            y + 5,
            x + 80,
            y + 40,
            fill="#B7C5D8",
            width=8
        )

        self.robot_parts.extend([
            left_arm,
            right_arm
        ])


        # ----------------------------------------------------
        # Head
        # ----------------------------------------------------

        head = self.canvas.create_rectangle(
            x - 42,
            y - 65,
            x + 42,
            y - 5,
            fill="#4E6077",
            outline="#D5E1EF",
            width=2
        )

        self.robot_parts.append(
            head
        )


        # ----------------------------------------------------
        # Eyes
        # ----------------------------------------------------

        left_eye = self.canvas.create_oval(
            x - 23,
            y - 42,
            x - 10,
            y - 29,
            fill="#38BDF8",
            outline=""
        )

        right_eye = self.canvas.create_oval(
            x + 10,
            y - 42,
            x + 23,
            y - 29,
            fill="#38BDF8",
            outline=""
        )

        self.robot_parts.extend([
            left_eye,
            right_eye
        ])


        # ----------------------------------------------------
        # Antenna
        # ----------------------------------------------------

        antenna_line = self.canvas.create_line(
            x,
            y - 65,
            x,
            y - 85,
            fill="#B7C5D8",
            width=3
        )

        antenna = self.canvas.create_oval(
            x - 6,
            y - 92,
            x + 6,
            y - 80,
            fill="#38BDF8",
            outline=""
        )

        self.robot_parts.extend([
            antenna_line,
            antenna
        ])


    # ========================================================
    # UPDATE ROBOT POSITION
    # ========================================================

    def redraw_robot(self):

        self.draw_robot(
            self.robot_x,
            self.robot_y
        )


    # ========================================================
    # MOVE LEFT
    # ========================================================

    def move_left(self):

        if self.is_moving:

            return


        target = max(
            LEFT_LIMIT,
            self.robot_x - MOVE_DISTANCE
        )

        if target == self.robot_x:

            self.robot_status.config(
                text="LEFT LIMIT REACHED"
            )

            return


        self.robot_status.config(
            text="← MOVING LEFT"
        )

        self.robot_detail.config(
            text="AI command: MOVE_LEFT"
        )

        self.animate_to(
            target
        )


    # ========================================================
    # MOVE RIGHT
    # ========================================================

    def move_right(self):

        if self.is_moving:

            return


        target = min(
            RIGHT_LIMIT,
            self.robot_x + MOVE_DISTANCE
        )

        if target == self.robot_x:

            self.robot_status.config(
                text="RIGHT LIMIT REACHED"
            )

            return


        self.robot_status.config(
            text="MOVING RIGHT →"
        )

        self.robot_detail.config(
            text="AI command: MOVE_RIGHT"
        )

        self.animate_to(
            target
        )


    # ========================================================
    # ANIMATE ROBOT
    # ========================================================

    def animate_to(
        self,
        target
    ):

        self.is_moving = True


        difference = target - self.robot_x


        if abs(difference) <= ANIMATION_STEP:

            self.robot_x = target

            self.redraw_robot()

            self.is_moving = False

            if self.current_command == "MOVE_LEFT":

                self.robot_status.config(
                    text="← ROBOT MOVED LEFT"
                )

            elif self.current_command == "MOVE_RIGHT":

                self.robot_status.config(
                    text="ROBOT MOVED RIGHT →"
                )

            else:

                self.robot_status.config(
                    text="ROBOT READY"
                )

            return


        if difference > 0:

            self.robot_x += ANIMATION_STEP

        else:

            self.robot_x -= ANIMATION_STEP


        self.redraw_robot()


        self.root.after(
            30,
            lambda: self.animate_to(target)
        )


    # ========================================================
    # EXECUTE COMMAND
    # ========================================================

    def execute_command(
        self,
        prediction,
        confidence,
        decision,
        command,
        reason=""
    ):

        # Update dashboard
        self.prediction_label.config(
            text=prediction
        )

        self.confidence_label.config(
            text=f"{confidence:.2f}"
        )

        self.decision_label.config(
            text=decision
        )

        self.command_label.config(
            text=command
        )


        self.current_command = command


        # ----------------------------------------------------
        # ACT
        # ----------------------------------------------------

        if decision == "ACT":

            if command == "MOVE_LEFT":

                self.move_left()

            elif command == "MOVE_RIGHT":

                self.move_right()

            else:

                self.robot_status.config(
                    text="ACT — UNKNOWN COMMAND"
                )


        # ----------------------------------------------------
        # WAIT
        # ----------------------------------------------------

        elif decision == "WAIT":

            self.robot_status.config(
                text="WAITING — NO MOVEMENT"
            )

            self.robot_detail.config(
                text=reason
                if reason
                else "AI decided it is not safe to move."
            )


        # ----------------------------------------------------
        # NONE
        # ----------------------------------------------------

        elif command == "NONE":

            self.robot_status.config(
                text="ROBOT STATIONARY"
            )


    # ========================================================
    # CHECK ROBOT COMMAND FILE
    # ========================================================

    def check_command_file(self):

        try:

            if COMMAND_FILE.exists():

                modification_time = (
                    COMMAND_FILE.stat().st_mtime
                )


                # Only process NEW command files
                if modification_time > self.last_command_mtime:

                    self.last_command_mtime = modification_time


                    with open(
                        COMMAND_FILE,
                        "r",
                        encoding="utf-8"
                    ) as f:

                        data = json.load(f)


                    prediction = data.get(
                        "prediction",
                        "---"
                    )

                    confidence = data.get(
                        "confidence",
                        0
                    )

                    decision = data.get(
                        "decision",
                        "---"
                    )

                    command = data.get(
                        "command",
                        "NONE"
                    )

                    reason = data.get(
                        "reason",
                        ""
                    )


                    print("\n" + "=" * 50)
                    print("ROBOT COMMAND RECEIVED")
                    print("=" * 50)

                    print(
                        f"Prediction : {prediction}"
                    )

                    print(
                        f"Confidence : {confidence}"
                    )

                    print(
                        f"Decision   : {decision}"
                    )

                    print(
                        f"Command    : {command}"
                    )

                    print(
                        f"Reason     : {reason}"
                    )


                    self.execute_command(

                        prediction=prediction,

                        confidence=float(
                            confidence
                        ),

                        decision=decision,

                        command=command,

                        reason=reason
                    )


        except json.JSONDecodeError:

            print(
                "Waiting for complete robot command..."
            )


        except Exception as e:

            print(
                "Robot simulator error:",
                e
            )


        # Check again after 300 ms
        self.root.after(
            POLL_INTERVAL,
            self.check_command_file
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = RobotSimulator(
        root
    )

    root.mainloop()