import unittest

import cv2
import numpy as np

from image_processor import process_image

from ocr_extractor import (
    validate_cnp,
    parse_mrz,
    mrz_checksum
)


class PipelineTests(unittest.TestCase):

    # test the document detection
    def test_scan(self):

        canvas = np.zeros(
            (850, 1200, 3),
            dtype=np.uint8
        )

        points = np.array([
            [90, 90],
            [1100, 125],
            [1050, 760],
            [140, 730]
        ])

        cv2.fillConvexPoly(
            canvas,
            points,
            (220, 220, 220)
        )

        result = process_image(canvas)

        self.assertTrue(
            result['success'],
            result.get('error')
        )

        self.assertEqual(
            result['stages']['warped'].shape,
            (700, 1000, 3)
        )

        for method in [
            'color',
            'clean',
            'binary',
            'normalized'
        ]:

            self.assertIn(
                method,
                result['rois']
            )

            self.assertIn(
                'mrz',
                result['rois'][method]
            )

    # test an image without a document
    def test_no_contour(self):

        image = np.zeros(
            (300, 400, 3),
            dtype=np.uint8
        )

        result = process_image(image)

        self.assertFalse(
            result['success']
        )

    # test the cnp control digit
    def test_invalid_cnp(self):

        self.assertFalse(
            validate_cnp('123')
        )

        self.assertFalse(
            validate_cnp('0000000000000')
        )

        # synthetic value for checksum testing only
        stem = '199999999999'

        remainder = sum(
            int(a) * int(b)
            for a, b in zip(
                stem,
                '279146358279'
            )
        ) % 11

        check = (
            1 if remainder == 10
            else remainder
        )

        self.assertTrue(
            validate_cnp(
                stem + str(check)
            )
        )

        self.assertFalse(
            validate_cnp(
                stem + str((check + 1) % 10)
            )
        )

    # test mrz parsing and expiry validation
    def test_mrz(self):

        line1 = (
            'IDROUTEST<<EXAMPLE'
        ).ljust(36, '<')

        document = 'ZZ000000<'
        birth = '000101'
        expiry = '340101'

        document_check = mrz_checksum(document)
        birth_check = mrz_checksum(birth)
        expiry_check = mrz_checksum(expiry)

        # verify the document checksum calculation
        self.assertEqual(document_check, 0)

        prefix = (
            document
            + str(document_check)
            + 'ROU'
            + birth
            + str(birth_check)
            + 'F'
            + expiry
        )

        line2 = (
            prefix + str(expiry_check)
        ).ljust(36, '<')

        result = parse_mrz(
            line1 + '\n' + line2
        )

        self.assertEqual(
            result['last_name'],
            'TEST'
        )

        self.assertEqual(
            result['first_name'],
            'EXAMPLE'
        )

        self.assertEqual(
            result['series'],
            'ZZ'
        )

        self.assertEqual(
            result['number'],
            '000000'
        )

        self.assertEqual(
            result['expiry_date'],
            '01.01.2034'
        )

        self.assertTrue(
            result['expiry_valid']
        )

        # test an incorrect expiry control digit
        invalid_line = (
            prefix
            + str((expiry_check + 1) % 10)
        ).ljust(36, '<')

        invalid_result = parse_mrz(
            line1 + '\n' + invalid_line
        )

        self.assertFalse(
            invalid_result['expiry_valid']
        )


if __name__ == '__main__':

    unittest.main()