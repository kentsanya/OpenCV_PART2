import cv2
import numpy as np


class FindObj:
    """
    Клас для виявлення об'єктів на зображенні за діапазонами кольорів у просторі HSV.

    Алгоритм:
    1. Конвертація зображення BGR -> HSV
    2. Побудова бінарної маски (inRange) для заданого діапазону кольору
    3. Дилатація маски для заповнення дрібних пропусків
    4. Пошук контурів на масці
    5. Фільтрація контурів за мінімальною площею
    6. Збереження обмежувального прямокутника та центру об'єкта
    """

    def __init__(self, image, colors):
        """
        :param image: зображення OpenCV (BGR numpy array)
        :param colors: словник кольорів вигляду
                       { назва: (lower_hsv, upper_hsv, min_area) }
        """
        self.image = image
        self.colors = colors
        # Словник з інформацією про чорні точки (маркери)
        self.information_about_black_points = dict()
        # Словник з інформацією про кольорові об'єкти
        self.information_about_objects = dict()

    def _findobject(self, lower, upper, size, color):
        """
        Внутрішній метод — виявляє об'єкти одного заданого кольору.

        :param lower: нижня межа кольору в HSV (numpy array)
        :param upper: верхня межа кольору в HSV (numpy array)
        :param size:  мінімальна площа контура (у пікселях²), дрібніші ігноруються
        :param color: рядкова назва кольору (для ключа словника та мітки)
        :return: словник знайдених об'єктів вигляду
                 { 'color+id': { number, color, xyObject, xUP, yUP, Weight, Height } }
        """
        # Конвертація зображення в кольоровий простір HSV
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)

        # Побудова бінарної маски: 255 — піксель входить у діапазон кольору, 0 — ні
        msk = cv2.inRange(hsv, lower, upper)

        # Дилатація маски ядром 3×3, щоб заповнити дрібні розриви в об'єктах
        kernal = np.ones((3, 3), np.uint8)
        msk = cv2.dilate(msk, kernal)

        dict_information = dict()

        # Пошук зовнішніх контурів на бінарній масці
        contours, hierarchy = cv2.findContours(
            msk, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        for pic, contour in enumerate(contours):
            area = cv2.contourArea(contour)

            # Ігноруємо дрібні шуми — лише об'єкти більше порогової площі
            if area > size:
                # Обмежувальний прямокутник: x, y — верхній лівий кут, w, h — розміри
                x, y, w, h = cv2.boundingRect(contour)

                # Центр об'єкта як середина обмежувального прямокутника
                xcenter = int((x + x + w) / 2)
                ycenter = int((y + y + h) / 2)

                # Зберігаємо дані об'єкта; ключ: 'color+порядковий_номер'
                dict_information.setdefault(
                    color + str(pic),
                    {
                        "number": pic,  # порядковий номер контуру
                        "color": color,  # назва кольору
                        "xyObject": (xcenter, ycenter),  # центр об'єкта (x, y)
                        "xUP": x,  # ліва межа прямокутника
                        "yUP": y,  # верхня межа прямокутника
                        "Weight": w,  # ширина прямокутника
                        "Height": h,  # висота прямокутника
                    },
                )
        return dict_information

    def return_black_points_coord(self):
        """
        Знаходить чорні точки (маркери) на зображенні.

        :return: словник знайдених чорних об'єктів
        """
        self.information_about_black_points.update(
            self._findobject(
                self.colors["black"][0],
                self.colors["black"][1],
                self.colors["black"][2],
                "black",
            )
        )
        return self.information_about_black_points

    def return_obj_coord(self):
        """
        Знаходить всі кольорові об'єкти (крім чорного).

        Увага: метод перезаписує результат при кожному кольорі — зберігається
        лише останній знайдений колір. Якщо потрібні всі кольори одночасно,
        слід використовувати .update() замість прямого присвоєння.

        :return: словник знайдених кольорових об'єктів
        """
        self.information_about_objects = dict()
        for color, value in self.colors.items():
            if color != "black":
                # Шукаємо об'єкти поточного кольору
                self.information_about_objects = self._findobject(
                    value[0], value[1], value[2], color
                )

        return self.information_about_objects
