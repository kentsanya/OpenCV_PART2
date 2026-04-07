import cv2


class DrawObj:
    """
    Клас для відображення результатів детекції на зображенні OpenCV.

    Відповідає за:
    - малювання обмежувальних прямокутників навколо знайдених об'єктів
    - відмітку центрів об'єктів точками
    - підпис координат і кольору кожного об'єкта
    - відображення позиції "руки" (arm)
    - малювання лінії від руки до найближчого об'єкта
    """

    def __init__(self, image, obj):
        """
        :param image: зображення OpenCV (BGR numpy array), на якому малюємо
        :param obj:   словник кольорів (той самий, що використовується в FindObj),
                      потрібен для отримання кольору ліній/прямокутників
        """
        self.obj = obj
        self.image = image

    def draw_points(self, draw_object):
        """
        Малює обмежувальні прямокутники, центри та текстові мітки для кожного
        знайденого об'єкта зі словника.

        :param draw_object: словник у форматі, що повертає FindObj
                            { ключ: { xyObject, xUP, yUP, Weight, Height, color } }
        """
        for number, value in draw_object.items():
            # Колір малювання — береться з нижньої межі HSV чорного кольору
            # (конвертується в tuple для OpenCV)
            style = tuple(int(x) for x in self.obj["black"][0])

            # Прямокутник навколо об'єкта: верхній лівий + нижній правий кути
            self.image = cv2.rectangle(
                self.image,
                (value["xUP"], value["yUP"]),  # верхній лівий
                (
                    value["xUP"] + value["Weight"],
                    value["yUP"] + value["Height"],
                ),  # нижній правий
                style,
                2,  # товщина рамки в пікселях
            )

            # Маленька точка в центрі об'єкта (радіус 1 піксель)
            cv2.circle(self.image, value["xyObject"], 1, style, 1)

            # Текстова мітка: координати центру та назва кольору
            # Виводиться трохи вище лівого верхнього кута прямокутника
            cv2.putText(
                self.image,
                f'{value["xyObject"][0]}, ' f'{value["xyObject"][1]}, {value["color"]}',
                (value["xUP"] - 10, value["yUP"] - 5),  # позиція тексту
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,  # розмір шрифту
                (0, 0, 0),  # чорний колір тексту
            )

    def draw_arm(self, arm_coordinate):
        """
        Малює кружечок, що позначає поточну позицію "руки" (arm / robot end-effector).

        :param arm_coordinate: кортеж (x, y) — позиція руки на зображенні
        """
        # Чорне коло радіусом 3 пікселі
        cv2.circle(self.image, arm_coordinate, 3, (0, 0, 0), 3)

    def draw_nearest_line(self, nearest_obj_coordinate, arm_coordinate):
        """
        Малює пряму лінію від найближчого об'єкта до позиції руки.

        :param nearest_obj_coordinate: координати (x, y) найближчого об'єкта
        :param arm_coordinate:         координати (x, y) руки
        """
        cv2.line(
            self.image,
            tuple(nearest_obj_coordinate),  # початок лінії — об'єкт
            tuple(arm_coordinate),  # кінець лінії — рука
            (0, 0, 0),  # чорний колір лінії
        )
