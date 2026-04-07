import numpy as np


class NearestObj:
    """
    Клас для визначення найближчого об'єкта до заданої точки ("руки").

    Використовує евклідову норму (L2-відстань) через numpy для ефективного
    порівняння відстаней одночасно до всіх об'єктів.
    """

    def _nearest_obj(self, obj_coordinate, arm_coordinate):
        """
        Знаходить координати об'єкта, що найближчий до arm_coordinate.

        :param obj_coordinate: numpy array форми (N, 2) — координати N об'єктів [[x1,y1], ...]
        :param arm_coordinate: список або масив [x, y] — позиція руки
        :return: numpy array [x, y] — координати найближчого об'єкта
        """
        # Обчислення евклідових відстаней від кожного об'єкта до руки
        # np.linalg.norm з axis=1 рахує норму по рядках (кожен рядок — один об'єкт)
        distances = np.linalg.norm(obj_coordinate - arm_coordinate, axis=1)

        # Індекс мінімальної відстані — найближчий об'єкт
        min_index = np.argmin(distances)

        # Діагностичний вивід у консоль
        print(f"a distance of {distances[min_index]}")
        print(f"min index {min_index}")
        print(f"dot {obj_coordinate[min_index]}")

        return obj_coordinate[min_index]

    def return_nearest_obj(self, obj_coordinate, arm_coordinate):
        """
        Публічний метод — конвертує словник об'єктів у масив координат
        і повертає координати найближчого до руки об'єкта.

        :param obj_coordinate: словник у форматі FindObj
                               { ключ: { 'xyObject': (x, y), ... } }
        :param arm_coordinate: список [x, y] — позиція руки
        :return: список [x, y] — координати найближчого об'єкта
        """
        # Витягуємо лише координати центрів об'єктів у список списків
        obj_coordinate_list = []
        for number, value in obj_coordinate.items():
            obj_coordinate_list.append(list(value["xyObject"]))

        # Передаємо numpy-масив у внутрішній метод і повертаємо результат як список
        return list(self._nearest_obj(np.array(obj_coordinate_list), arm_coordinate))
