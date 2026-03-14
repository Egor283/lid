#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Vector3
import numpy as np
import math

class FreeSpaceDetector(Node):
    """
    Узел для обнаружения самого широкого свободного пространства по данным лидара.
    Подписывается на /scan, анализирует секторы без препятствий и публикует результат в /free_direction.
    """
    
    def __init__(self):
        super().__init__('free_space_detector')
        
        # Объявляем ТОЛЬКО пользовательские параметры (НЕ включая use_sim_time)
        self.declare_parameter('min_free_range', 1.0)  # минимальная дистанция для считания пространства свободным
        self.declare_parameter('max_range_threshold', 0.9)  # порог от максимальной дистанции (если измерение > max_range*порог, считаем свободным)
        self.declare_parameter('min_sector_width', 0.1)  # минимальная ширина сектора для учета (рад)
        self.declare_parameter('angle_offset', 0.0)  # смещение угла (для калибровки)
        self.declare_parameter('publish_rate', 10.0)  # частота публикации (Hz)
        
        # Получаем пользовательские параметры
        self.min_free_range = self.get_parameter('min_free_range').value
        self.max_range_threshold = self.get_parameter('max_range_threshold').value
        self.min_sector_width = self.get_parameter('min_sector_width').value
        self.angle_offset = self.get_parameter('angle_offset').value
        self.publish_rate = self.get_parameter('publish_rate').value
        
        # Получаем системный параметр use_sim_time (НЕ объявляем, а только читаем)
        self.use_sim_time = self.get_parameter_or('use_sim_time', False).value
        
        # Состояние узла
        self.latest_scan = None
        self.scan_received = False
        self.free_direction = Vector3()
        
        # Создаем подписчика на топик /scan
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10  # QoS depth
        )
        
        # Создаем издателя для свободного направления
        self.free_dir_pub = self.create_publisher(
            Vector3,
            '/free_direction',
            10
        )
        
        # Таймер для периодической публикации
        self.timer = self.create_timer(
            1.0 / self.publish_rate,
            self.publish_free_direction
        )
        
        # Статистика
        self.scan_count = 0
        self.publish_count = 0
        
        # Логируем запуск
        self.get_logger().info('Free Space Detector initialized')
        self.get_logger().info(f'Min free range: {self.min_free_range} m')
        self.get_logger().info(f'Max range threshold: {self.max_range_threshold}')
        self.get_logger().info(f'Min sector width: {self.min_sector_width} rad')
        self.get_logger().info(f'Publish rate: {self.publish_rate} Hz')
        self.get_logger().info(f'Use sim time: {self.use_sim_time}')
        self.get_logger().info(f'Subscribed to /scan')
        self.get_logger().info(f'Publishing to /free_direction')

    def scan_callback(self, msg):
        """
        Обработчик сообщений лидара.
        Сохраняет последний скан для обработки.
        
        Args:
            msg: сообщение LaserScan
        """
        self.latest_scan = msg
        self.scan_received = True
        self.scan_count += 1
        
        self.get_logger().debug(
            f'Received scan #{self.scan_count}: '
            f'{len(msg.ranges)} points, '
            f'angle_min={msg.angle_min:.2f}, '
            f'angle_max={msg.angle_max:.2f}',
            throttle_duration_sec=1.0
        )

    def find_free_sectors(self, scan_msg):
        """
        Анализирует скан лидара и находит свободные секторы.
        
        Args:
            scan_msg: сообщение LaserScan
            
        Returns:
            list: список словарей с информацией о свободных секторах
                  каждый сектор: {'start_idx': int, 'end_idx': int, 
                                  'start_angle': float, 'end_angle': float,
                                  'width': float, 'min_range': float}
        """
        ranges = np.array(scan_msg.ranges)
        
        # Заменяем inf и nan на максимальную дистанцию
        ranges = np.nan_to_num(ranges, nan=scan_msg.range_max, posinf=scan_msg.range_max, neginf=scan_msg.range_min)
        
        # Определяем маску свободного пространства
        # Точка считается свободной, если:
        # 1. Расстояние больше min_free_range ИЛИ
        # 2. Расстояние близко к максимальному (считаем что там нет препятствия)
        free_mask = (ranges >= self.min_free_range) | (ranges >= scan_msg.range_max * self.max_range_threshold)
        
        # Находим непрерывные секторы свободного пространства
        sectors = []
        in_free_sector = False
        start_idx = 0
        
        for i in range(len(free_mask)):
            if free_mask[i] and not in_free_sector:
                # Начало свободного сектора
                in_free_sector = True
                start_idx = i
            elif not free_mask[i] and in_free_sector:
                # Конец свободного сектора
                in_free_sector = False
                end_idx = i - 1
                
                # Вычисляем углы
                start_angle = scan_msg.angle_min + start_idx * scan_msg.angle_increment
                end_angle = scan_msg.angle_min + end_idx * scan_msg.angle_increment
                
                # Учитываем циклический характер скана
                if end_angle < start_angle:
                    end_angle += 2 * math.pi
                
                width = end_angle - start_angle
                
                # Находим минимальную дистанцию в секторе
                min_range = np.min(ranges[start_idx:end_idx+1])
                
                # Сохраняем сектор, если он достаточно широкий
                if width >= self.min_sector_width:
                    sectors.append({
                        'start_idx': start_idx,
                        'end_idx': end_idx,
                        'start_angle': start_angle,
                        'end_angle': end_angle,
                        'width': width,
                        'min_range': min_range
                    })
        
        # Проверяем, не остался ли открытый сектор в конце (с учетом цикличности)
        if in_free_sector:
            end_idx = len(free_mask) - 1
            start_angle = scan_msg.angle_min + start_idx * scan_msg.angle_increment
            end_angle = scan_msg.angle_min + end_idx * scan_msg.angle_increment
            
            # Для циклического скана, проверяем, не соединяется ли конец с началом
            if free_mask[0] and start_idx == 0:
                # Сектор проходит через 0/360 градусов
                # Объединяем с начальным сектором, если он есть
                if sectors and sectors[0]['start_idx'] == 0:
                    # Объединяем
                    sectors[0]['end_idx'] = end_idx
                    sectors[0]['end_angle'] = end_angle + 2 * math.pi
                    sectors[0]['width'] = sectors[0]['end_angle'] - sectors[0]['start_angle']
                    sectors[0]['min_range'] = min(sectors[0]['min_range'], np.min(ranges[start_idx:end_idx+1]))
                else:
                    width = (2 * math.pi) - (start_angle - scan_msg.angle_min) + (end_angle - scan_msg.angle_min)
                    if width >= self.min_sector_width:
                        sectors.append({
                            'start_idx': start_idx,
                            'end_idx': end_idx,
                            'start_angle': start_angle,
                            'end_angle': end_angle + 2 * math.pi,
                            'width': width,
                            'min_range': np.min(ranges[start_idx:end_idx+1])
                        })
            else:
                end_angle = end_angle
                width = end_angle - start_angle
                if width >= self.min_sector_width:
                    sectors.append({
                        'start_idx': start_idx,
                        'end_idx': end_idx,
                        'start_angle': start_angle,
                        'end_angle': end_angle,
                        'width': width,
                        'min_range': np.min(ranges[start_idx:end_idx+1])
                    })
        
        return sectors

    def find_widest_free_direction(self, scan_msg):
        """
        Находит самое широкое свободное направление.
        
        Args:
            scan_msg: сообщение LaserScan
            
        Returns:
            tuple: (угол направления (рад), минимальная дистанция, ширина сектора (рад))
                   или None, если нет свободного пространства
        """
        sectors = self.find_free_sectors(scan_msg)
        
        if not sectors:
            return None
        
        # Находим самый широкий сектор
        widest_sector = max(sectors, key=lambda s: s['width'])
        
        # Вычисляем средний угол сектора
        center_angle = (widest_sector['start_angle'] + widest_sector['end_angle']) / 2.0
        
        # Нормализуем угол в диапазон [-pi, pi]
        center_angle = self.normalize_angle(center_angle)
        
        return (center_angle, widest_sector['min_range'], widest_sector['width'])

    def normalize_angle(self, angle):
        """
        Нормализует угол в диапазон [-pi, pi].
        
        Args:
            angle: угол в радианах
            
        Returns:
            float: нормализованный угол
        """
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle

    def publish_free_direction(self):
        """Публикует самое широкое свободное направление."""
        
        if not self.scan_received:
            self.get_logger().info(
                'Waiting for scan data...',
                throttle_duration_sec=2.0
            )
            return
        
        if self.latest_scan is None:
            return
        
        # Находим самое широкое свободное направление
        result = self.find_widest_free_direction(self.latest_scan)
        
        if result is None:
            # Нет свободного пространства
            msg = Vector3()
            msg.x = 0.0
            msg.y = 0.0
            msg.z = 0.0
            self.get_logger().warn('No free space detected!', throttle_duration_sec=1.0)
        else:
            angle, min_range, width = result
            
            # Создаем сообщение
            msg = Vector3()
            msg.x = float(angle + self.angle_offset)  # угол направления
            msg.y = float(min_range)                   # минимальная дальность
            msg.z = float(width)                        # ширина сектора
            
            # Логируем результат
            if self.publish_count % 10 == 0:
                angle_deg = math.degrees(msg.x)
                width_deg = math.degrees(msg.z)
                self.get_logger().info(
                    f'Free direction: angle={msg.x:.2f} rad ({angle_deg:.1f}°), '
                    f'distance={msg.y:.2f} m, width={msg.z:.2f} rad ({width_deg:.1f}°)'
                )
        
        # Публикуем сообщение
        self.free_dir_pub.publish(msg)
        self.publish_count += 1

    def get_statistics(self):
        """
        Возвращает статистику работы узла.
        
        Returns:
            dict: словарь со статистикой
        """
        return {
            'scan_received': self.scan_received,
            'scan_count': self.scan_count,
            'publish_count': self.publish_count,
            'min_free_range': self.min_free_range,
            'min_sector_width': self.min_sector_width
        }


def main(args=None):
    rclpy.init(args=args)
    
    node = FreeSpaceDetector()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Выводим статистику при завершении
        stats = node.get_statistics()
        node.get_logger().info('\n' + '='*50)
        node.get_logger().info('Free Space Detector shutting down')
        node.get_logger().info(f'Scans received: {stats["scan_count"]}')
        node.get_logger().info(f'Directions published: {stats["publish_count"]}')
        node.get_logger().info('='*50)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
