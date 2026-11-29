import unittest
import cv2
import numpy as np
from image_processor import scan_document, process_image
from ocr_extractor import validate_cnp, parse_mrz, mrz_checksum

class PipelineTests(unittest.TestCase):
    def test_scan(self):
        canvas = np.zeros((850,1200,3), dtype=np.uint8)
        cv2.fillConvexPoly(canvas, np.array([[90,90],[1100,125],[1050,760],[140,730]]), (220,220,220))
        result = process_image(canvas)
        self.assertTrue(result['success'])
        self.assertEqual(result['stages']['warped'].shape, (700,1000,3))
        self.assertIn('mrz', result['rois'])

    def test_no_contour(self):
        self.assertFalse(scan_document(np.zeros((300,400,3),np.uint8))['success'])

    def test_invalid_cnp(self):
        self.assertFalse(validate_cnp('123'))
        self.assertFalse(validate_cnp('0000000000000'))
        # use a deliberately impossible date; checksum-only behaviour
        stem = '199999999999'
        r = sum(int(a)*int(b) for a,b in zip(stem,'279146358279')) % 11
        check = 1 if r==10 else r
        self.assertTrue(validate_cnp(stem+str(check)))
        self.assertFalse(validate_cnp(stem+str((check+1)%10)))

    def test_mrz(self):
        line1 = 'IDROUTEST<<EXAMPLE'.ljust(36,'<')
        doc = 'ZZ000000<'
        line2 = (doc+str(mrz_checksum(doc))+'ROU').ljust(36,'<')
        result = parse_mrz(line1+'\n'+line2)
        self.assertTrue(result['mrz_document_valid'])
        self.assertEqual(result['nume'], 'TEST')
        self.assertEqual(result['numar'], '000000')
        self.assertFalse(parse_mrz(line1+'\n'+line2[:-1])['mrz_document_valid'])
