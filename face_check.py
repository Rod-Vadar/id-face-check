import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2 as cv
from PIL import Image, ImageTk

MODEL_DIR = Path(__file__).resolve().parent

class Camera:
    def __init__(self):
        self.capture = None

    def open(self):
        self.capture = cv.VideoCapture(0)
        if not self.capture.isOpened():
            self.close()
            return False
        return True

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def read(self):
        if self.capture is not None:
            success, frame = self.capture.read()

            if success:
                return frame

        return None

class FaceEngine:

    # load models
    def __init__(self):
        self.face_detector = cv.FaceDetectorYN.create(
            str(MODEL_DIR / "face_detection_yunet_2026may.onnx"),
            '',
            (320, 320),
            0.9,
            0.3,
            5000   
        )

        self.face_recognizer = cv.FaceRecognizerSF.create(
            str(MODEL_DIR / "face_recognition_sface_2021dec.onnx"),
            ""
        )

    # detect face
    def detect_face(self, frame):

        height, width = frame.shape[:2]

        self.face_detector.setInputSize(
            (width, height)
        )

        _, faces = self.face_detector.detect(frame)

        if faces is not None and len(faces) == 1:
            return faces[0]

        return None

    # align face
    def align_face(self, frame, face):

        aligned_face = self.face_recognizer.alignCrop(
            frame,
            face
        )

        return aligned_face

    # face embedding features
    def get_features(self, aligned_face):

        features = self.face_recognizer.feature(
            aligned_face
        )

        return features

    # process features
    def process_face(self, frame):

        face = self.detect_face(frame)

        if face is None:
            return None

        aligned_face = self.align_face(
            frame,
            face
        )

        features = self.get_features(
            aligned_face
        )

        return features

    # compare features
    def compare(self, person_features, id_features):

        similarity = self.face_recognizer.match(
            person_features,
            id_features,
            cv.FaceRecognizerSF_FR_COSINE
        )

        return similarity
    
class FaceCheckApp:

    def __init__(self, root):
        self.root = root

        self.root.title('ID Face Check')
        self.root.geometry('1100x800')
        self.root.minsize(900, 670)
        self.root.configure(bg='#111827')

    # Header
        self.header = tk.Frame(
            self.root,
            bg='#1F2937',
            height=70
        )
        self.header.pack(
            fill='x'
        )
        self.header.pack_propagate(False)

        self.content = tk.Frame(
            self.root,
            bg='#111827'
        )
        self.content.pack(
            fill='both',
            expand=True,
            padx=30,
            pady=25
        )
        self.content.columnconfigure(
            0,
            weight=1
        )
        self.content.columnconfigure(
            1,
            weight=1
        )

        self.content.rowconfigure(
            0,
            weight=1
        )

    # Title
        self.title_label = tk.Label(
            self.header,
            text='ID FACE CHECK',
            bg='#1F2937',
            fg='white',
            font=('Segoe UI', 20, 'bold')
        )
        self.title_label.pack(
            side='left',
            padx=30
        )

    # Camera Toggle
        self.camera_on = False
        self.camera_after_id = None
        self.camera = Camera()
        self.face_engine = FaceEngine()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.state = 'CAPTURE_PERSON'

    # image frames
        self.current_frame_hi_res = None

        self.person_frame_hi_res = None
        self.person_frame_low_res = None
        self.person_features = None
        self.id_frame_hi_res = None
        self.id_frame_low_res = None
        self.id_features = None

        self.camera_control = tk.Frame(
            self.header,
            bg="#1F2937"
        )

        self.camera_control.pack(
            side='right',
            padx=30
        )

        self.camera_text = tk.Label(
            self.camera_control,
            text="CAMERA",
            bg="#1F2937",
            fg="#D1D5DB",
            font=("Segoe UI", 10, "bold")
        )

        self.camera_text.pack(
            side="left",
            padx=(0, 10)
        )

        

        self.camera_toggle = tk.Canvas(
            self.camera_control,
            width=46,
            height=24,
            bg="#1F2937",
            highlightthickness=0,
            cursor="hand2"
        )

        self.camera_toggle.pack(
            side="left"
        )

        self.camera_toggle.bind(
            '<Button-1>',
            lambda event: self.toggle_camera()
        )

        self.camera_toggle.create_oval(
            2, 2, 22, 22,
            fill="#4B5563",
            outline="",
            tags='track'
        )

        self.camera_toggle.create_oval(
            24, 2, 44, 22,
            fill="#4B5563",
            outline="",
            tags='track'
        )

        self.camera_toggle.create_rectangle(
            12, 2, 34, 22,
            fill="#4B5563",
            outline="",
            tags='track'
        )

        self.camera_knob = self.camera_toggle.create_oval(
            4, 4, 20, 20,
            fill="white",
            outline=""
        )

    # person
        self.person_card = tk.Frame(
            self.content,
            bg='#1F2937'
            
        )

        self.person_card.grid(
            row=0,
            column=0,
            sticky='nsew',
            padx=(0, 10)
        )

        self.person_title = tk.Label(
            self.person_card,
            text='PERSON',
            bg='#1F2937',
            fg='white',
            font=('Segoe UI', 14, 'bold')
        )

        self.person_title.pack(
            anchor='w',
            padx=20,
            pady=(18, 12)
        )

        self.person_image = tk.Canvas(
            self.person_card,
            bg='#0B1220',
            highlightthickness=0
        )

        self.person_image.pack(
            fill='both',
            expand=True,
            padx=20
        )

        self.person_placeholder = self.person_image.create_text(
            0,
            0,
            text="CAMERA OFF",
            fill="#6B7280",
            font=("Segoe UI", 13)
        )

        self.person_canvas_image = self.person_image.create_image(
            0,
            0,
            anchor="center"
        )

        self.person_image.bind(
            "<Configure>",
            self.resize_person_canvas
        )

        

        self.capture_person_button = tk.Button(
            self.person_card,
            text='CAPTURE PERSON',
            command=self.capture_person,
            font=("Segoe UI", 11, "bold"),
            bg="#374151",
            fg="#9CA3AF",
            activebackground="#374151",
            activeforeground="#9CA3AF",
            relief="flat",
            borderwidth=0,
            cursor="hand2"
        )

        self.capture_person_button.pack(
            before=self.person_image,
            side="bottom",
            fill="x",
            padx=20,
            pady=18,
            ipady=8
        )

    # ID
        self.id_card = tk.Frame(
            self.content,
            bg="#1F2937"
            
        )

        self.id_card.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(10, 0)
        )

       

        self.id_title = tk.Label(
            self.id_card,
            text="ID",
            bg="#1F2937",
            fg="white",
            font=("Segoe UI", 14, "bold")
        )

        self.id_title.pack(
            anchor="w",
            padx=20,
            pady=(18, 12)
        )

        self.id_image = tk.Canvas(
            self.id_card,
            bg="#0B1220",
            highlightthickness=0
        )

        self.id_image.pack(
            fill="both",
            expand=True,
            padx=20
        )

        self.id_placeholder = self.id_image.create_text(
            0,
            0,
            text="WAITING FOR PERSON",
            fill="#6B7280",
            font=("Segoe UI", 13)
        )

        self.id_canvas_image = self.id_image.create_image(
            0,
            0,
            anchor="center"
        )

        self.id_image.bind(
            "<Configure>",
            self.resize_id_canvas
        )        

        self.capture_id_button = tk.Button(
            self.id_card,
            text="CAPTURE ID",
            command=self.capture_id,
            font=("Segoe UI", 11, "bold"),
            bg="#374151",
            fg="#9CA3AF",
            activebackground="#374151",
            activeforeground="#9CA3AF",
            relief="flat",
            borderwidth=0,
            cursor="arrow"
        )

        self.capture_id_button.pack(
            before=self.id_image,
            side="bottom",
            fill="x",
            padx=20,
            pady=18,
            ipady=8
        )

    # Results
        self.result_card = tk.Frame(
        self.content,
        bg="#1F2937"
        
        )

        self.result_card.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(20, 0)
        )

        

        self.result_title = tk.Label(
            self.result_card,
            text="FACE SIMILARITY",
            bg="#1F2937",
            fg="#9CA3AF",
            font=("Segoe UI", 10, "bold")
        )

        self.result_title.pack(
            pady=(15, 0)
        )

        self.similarity_label = tk.Label(
            self.result_card,
            text="--",
            bg="#1F2937",
            fg="white",
            font=("Segoe UI", 26, "bold")
        )

        self.similarity_label.pack()

        self.result_status = tk.Label(
            self.result_card,
            text="Capture person and ID to continue",
            bg="#1F2937",
            fg="#6B7280",
            font=("Segoe UI", 10)
        )

        self.result_status.pack()

    # Compare
        self.compare_button = tk.Button(
            self.content,
            text="COMPARE",
            command=self.compare_faces,
            font=("Segoe UI", 11, "bold"),
            bg="#374151",
            fg="#9CA3AF",
            activebackground="#374151",
            activeforeground="#9CA3AF",
            relief="flat",
            borderwidth=0,
            cursor="arrow"
        )

        self.compare_button.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(15, 0),
            ipady=8
        )
    # hide compare button
        self.compare_button.grid_remove()
    # Reset
        self.reset_button = tk.Button(
            self.content,
            text="RESET",
            command=self.reset,
            font=("Segoe UI", 11, "bold"),
            bg="#1F2937",
            fg="#D1D5DB",
            activebackground="#374151",
            activeforeground="white",
            relief="flat",
            borderwidth=0,
            cursor="hand2"
        )

        self.reset_button.grid(
            row=3,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(10, 0),
            ipady=8
        )

        self.update_interface()

    # resize cam area person
    def resize_person_canvas(self, event):

        self.person_image.coords(
            self.person_placeholder,
            event.width / 2,
            event.height / 2
        )

        self.person_image.coords(
            self.person_canvas_image,
            event.width / 2,
            event.height / 2
        )

    # resize cam area ID
    def resize_id_canvas(self, event):

        self.id_image.coords(
            self.id_placeholder,
            event.width / 2,
            event.height / 2
        )

        self.id_image.coords(
            self.id_canvas_image,
            event.width / 2,
            event.height / 2
        )

    # Toggle camera
    def toggle_camera(self):
        if not self.camera_on:
            if not self.camera.open():
                messagebox.showerror("Camera error", "Could not open the camera. Check that it is connected and available.", parent=self.root)
                return
            self.camera_on = True

            self.update_camera()

            self.camera_toggle.itemconfig(
                "track",
                fill="#2563EB"
            )

            self.camera_toggle.coords(
                self.camera_knob,
                26, 4, 42, 20
            )

        else:
            self.camera_on = False
            if self.camera_after_id is not None:
                self.root.after_cancel(self.camera_after_id)
                self.camera_after_id = None
            self.camera.close()
            self.current_frame_hi_res = None

            if self.state == "CAPTURE_PERSON":

                self.person_image.itemconfig(
                    self.person_canvas_image,
                    image=""
                )

                self.person_image.itemconfig(
                    self.person_placeholder,
                    text="CAMERA OFF"
                )

            elif self.state == "CAPTURE_ID":

                self.id_image.itemconfig(
                    self.id_canvas_image,
                    image=""
                )

                self.id_image.itemconfig(
                    self.id_placeholder,
                    text="CAMERA OFF"
                )

            self.camera_toggle.itemconfig(
                "track",
                fill="#4B5563"
            )

            self.camera_toggle.coords(
                self.camera_knob,
                4, 4, 20, 20
            )

        self.update_interface()

    # Update Camera
    def update_camera(self):
        self.camera_after_id = None
        if self.camera_on:
            frame = self.camera.read()

            if frame is not None:
                had_frame = self.current_frame_hi_res is not None
                self.current_frame_hi_res = frame.copy()
                frame = cv.cvtColor(
                    frame,
                    cv.COLOR_BGR2RGB
                )

                image = Image.fromarray(frame)

                if self.state == 'CAPTURE_PERSON':

                    canvas_width = self.person_image.winfo_width()
                    canvas_height = self.person_image.winfo_height()

                    image.thumbnail(
                        (canvas_width, canvas_height)
                    )

                    self.video_image = ImageTk.PhotoImage(image)

                    self.person_image.itemconfig(
                        self.person_canvas_image,
                        image=self.video_image
                    )

                    self.person_image.itemconfig(
                        self.person_placeholder,
                        text=""
                    )
                elif self.state == "CAPTURE_ID":

                    canvas_width = self.id_image.winfo_width()
                    canvas_height = self.id_image.winfo_height()

                    image.thumbnail(
                        (canvas_width, canvas_height)
                    )

                    self.video_image = ImageTk.PhotoImage(image)

                    self.id_image.itemconfig(
                        self.id_canvas_image,
                        image=self.video_image
                    )

                    self.id_image.itemconfig(
                        self.id_placeholder,
                        text=""
                    )
                if not had_frame:
                    self.result_status.config(text="")
                    self.update_interface()
            else:
                self.current_frame_hi_res = None
                if self.state == "CAPTURE_PERSON":
                    self.person_image.itemconfig(self.person_canvas_image, image="")
                    self.person_image.itemconfig(self.person_placeholder, text="CAMERA UNAVAILABLE")
                elif self.state == "CAPTURE_ID":
                    self.id_image.itemconfig(self.id_canvas_image, image="")
                    self.id_image.itemconfig(self.id_placeholder, text="CAMERA UNAVAILABLE")
                self.result_status.config(text="Camera frame unavailable. Check the camera.", fg="white")
                self.update_interface()
                    

            self.camera_after_id = self.root.after(
                33,
                self.update_camera
            )

    # Capture person image
    def capture_person(self):
        if self.current_frame_hi_res is not None:
            self.person_frame_hi_res = self.current_frame_hi_res.copy()

            self.person_features = self.face_engine.process_face(
                self.person_frame_hi_res
            )

            if self.person_features is None:
                self.result_status.config(
                    text="Show exactly one clear face and try again",
                    fg="white"
                )

                return

            self.result_status.config(
                text=""
            )

            self.person_frame_low_res = self.video_image

            self.person_image.itemconfig(
                self.person_canvas_image,
                image=self.person_frame_low_res
            )

            self.person_image.itemconfig(
                self.person_placeholder,
                text=""
            )

            self.state = 'CAPTURE_ID'
            # Require a new preview frame before capturing the ID.
            self.current_frame_hi_res = None
            self.update_interface()

    def capture_id(self):
        if self.current_frame_hi_res is not None:
            self.id_frame_hi_res = self.current_frame_hi_res.copy()

            self.id_features = self.face_engine.process_face(
                self.id_frame_hi_res
            )

            if self.id_features is None:
                self.result_status.config(
                    text="Show exactly one clear face and try again",
                    fg="white"
                )

                return

            self.result_status.config(
                text=""
            )

            self.id_frame_low_res = self.video_image

            self.id_image.itemconfig(
                self.id_canvas_image,
                image=self.id_frame_low_res
            )

            self.id_image.itemconfig(
                self.id_placeholder,
                text=""
            )

            self.state = 'READY_TO_COMPARE'
            self.update_interface()

    # restore compare and reset buttons

    def update_interface(self):

        if self.state == "CAPTURE_PERSON":

            self.capture_person_button.config(
                text="CAPTURE PERSON",
                bg="#374151",
                fg="#9CA3AF",
                disabledforeground='#9CA3AF',
                activebackground="#374151",
                activeforeground="#9CA3AF"
            )

            if self.camera_on and self.current_frame_hi_res is not None:
                self.capture_person_button.config(
                    state="normal",
                    cursor="hand2"
                )
            else:
                self.capture_person_button.config(
                    state="disabled",
                    cursor="arrow"
                )

            self.capture_id_button.config(
                text="CAPTURE ID",
                bg="#374151",
                fg="#9CA3AF",
                disabledforeground="#9CA3AF",
                activebackground="#374151",
                activeforeground="#9CA3AF",
                state='disabled',
                cursor='arrow'
            )

            
            self.compare_button.config(
                text="COMPARE",
                bg="#374151",
                fg="#9CA3AF",
                activebackground="#374151",
                activeforeground="#9CA3AF",
                state="normal",
                cursor="hand2"
            )

            self.compare_button.grid_remove()
            self.reset_button.grid()

        elif self.state == "CAPTURE_ID":

            self.capture_person_button.config(
                text="✓  PERSON CAPTURED",
                bg="#16A34A",
                fg="white",
                disabledforeground='white',
                activebackground="#15803D",
                activeforeground="white",
                state='disabled',
                cursor='arrow'
            )

            self.capture_id_button.config(
                text="CAPTURE ID",
                bg="#374151",
                fg="#9CA3AF",
                disabledforeground="#9CA3AF",
                activebackground="#374151",
                activeforeground="#9CA3AF"
            )

            if self.camera_on and self.current_frame_hi_res is not None:
                self.capture_id_button.config(
                    state="normal",
                    cursor="hand2"
                )
            else:
                self.capture_id_button.config(
                    state="disabled",
                    cursor="arrow"
                )
        
        

            self.compare_button.grid_remove()
            self.reset_button.grid()

        elif self.state == "READY_TO_COMPARE":

            self.capture_person_button.config(
                text="✓  PERSON CAPTURED",
                bg="#16A34A",
                fg="white",
                disabledforeground="white",
                activebackground="#15803D",
                activeforeground="white",
                state="disabled",
                cursor="arrow"
            )

            self.capture_id_button.config(
                text="✓  ID CAPTURED",
                bg="#16A34A",
                fg="white",
                disabledforeground='white',
                activebackground="#15803D",
                activeforeground="white",
                state="disabled",
                cursor="arrow"
            )

            self.compare_button.grid()
            self.reset_button.grid()

        
        elif self.state == "RESULT":

            self.capture_person_button.config(
                text="✓  PERSON CAPTURED",
                bg="#16A34A",
                fg="white",
                disabledforeground="white",
                state="disabled",
                cursor="arrow"
            )

            self.capture_id_button.config(
                text="✓  ID CAPTURED",
                bg="#16A34A",
                fg="white",
                disabledforeground="white",
                state="disabled",
                cursor="arrow"
            )

            self.compare_button.config(
                text="✓  COMPARED",
                bg="#16A34A",
                fg="white",
                disabledforeground='white',
                activebackground="#15803D",
                activeforeground="white",
                state="disabled",
                cursor="arrow"
            )

            self.compare_button.grid()
            self.reset_button.grid()
    # compare function

    def compare_faces(self):
        if self.person_features is None or self.id_features is None:
            return

        similarity = self.face_engine.compare(
            self.person_features,
            self.id_features
        )

        self.similarity_label.config(
            text=f"{similarity:.3f}"
        )

        self.result_status.config(
            text=""
        )

        self.state = "RESULT"
        self.update_interface()

    # reset function
    def reset(self):

        self.person_frame_hi_res = None
        self.person_frame_low_res = None
        self.person_features = None
        
        self.id_frame_hi_res = None
        self.id_frame_low_res = None
        self.id_features = None
        self.current_frame_hi_res = None

        self.similarity_label.config(
            text='--'
        )

        self.result_status.config(
            text="",
            fg="#6B7280"
        )

        self.state = "CAPTURE_PERSON"

        self.person_image.itemconfig(
            self.person_canvas_image,
            image=""
        )

        self.person_image.itemconfig(
            self.person_placeholder,
            text="CAMERA OFF"
        )

        self.id_image.itemconfig(
            self.id_canvas_image,
            image=""
        )

        self.id_image.itemconfig(
            self.id_placeholder,
            text="WAITING FOR PERSON"
        )

        self.update_interface()

    def close(self):
        self.camera_on = False
        if self.camera_after_id is not None:
            self.root.after_cancel(self.camera_after_id)
            self.camera_after_id = None
        self.camera.close()
        self.root.destroy()

def main():
    root = tk.Tk()
    try:
        FaceCheckApp(root)
    except (cv.error, OSError) as exc:
        messagebox.showerror(
            "Startup error",
            f"Could not load the face models. Check that both ONNX files are next to this script.\n\n{exc}",
            parent=root,
        )
        root.destroy()
        return
    root.mainloop()

if __name__ == "__main__":
    main()
