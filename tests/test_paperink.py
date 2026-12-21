# SPDX-License-Identifier: AGPL-3.0-only
import json
import unittest
import numpy as np

from inkmotion.paperink import parse


def doc(source='webkit-pointer'):
    return dict(schema='paperink/1', source=source,
                canvas=dict(width=850, height=1200, unit='css-px' if source=='webkit-pointer' else 'pt'),
                label='一张纸', hover=[dict(x=13, y=15, t=2, zOffset=.2)],
                strokes=[dict(tool='pen', points=[
                    dict(x=10+3*i, y=15+4*i, t=120*j+10*i, width=4.5,
                         phase=phase, pressure=p, altitude=1., azimuth=2.)
                    for i, (phase, p) in enumerate(zip(['down','move','move','up'], [.7,.5,.15,0.]))])
                    for j in range(2)])


def encode(d):
    return json.dumps(d, ensure_ascii=False).encode()


class ImportTests(unittest.TestCase):
    def test_browser_source_uses_legacy_css_units_and_pressure_mask(self):
        old = doc()
        new = dict(old, source='web-pointer')
        legacy = parse(encode(old))
        page = parse(encode(new))
        self.assertEqual(page.unit, 'css-px')
        np.testing.assert_equal(page.points, legacy.points)
        np.testing.assert_equal(page.measured, legacy.measured)
        new['canvas']['unit'] = 'pt'
        with self.assertRaises(ValueError):
            parse(encode(new))

    def test_native(self):
        d = doc('uikit')
        p = d['strokes'][0]['points']
        p[0].update(initial=dict(force=2., pending=1), corrections=[dict(force=4., maxForce=6., pending=0)])
        p[1].update(initial=dict(estimated=2, pending=2))
        raw = encode(d)
        page = parse(raw)
        self.assertEqual(raw, page.raw)
        self.assertEqual(page.unit, 'pt')
        self.assertEqual(page.channel('force')[0], 4.)
        self.assertEqual(page.measured.tolist()[:4], [True,False,True,False])
        self.assertEqual(page.channel('pressure')[3], 0.)
        self.assertEqual(page.data['hover'], d['hover'])

    def test_web(self):
        d = doc()
        page = parse(encode(d))
        self.assertEqual(len(page.points), 8)
        self.assertEqual(page.tensors()['next_down'].tolist(), [True,True,True,False]*2)
        np.testing.assert_allclose(page.velocity[1], [300.,400.])
        self.assertTrue(np.isnan(page.velocity[4]).all())
        self.assertEqual(page.training_example('林木', hold='天地')['transcript'], '林木')
        with self.assertRaises(ValueError):
            page.training_example('林木', hold='地林')
        with self.assertRaises(ValueError):
            page.training_example('', hold='')

    def test_bad_events(self):
        for key, val in [('phase','down'),('t',-1),('pressure',1.1),('width',0),('x',float('nan'))]:
            d = doc()
            d['strokes'][0]['points'][1][key] = val
            with self.assertRaises(ValueError):
                parse(encode(d))
        d = doc()
        d['strokes'][0]['points'][1]['t']=0
        self.assertTrue(np.isnan(parse(encode(d)).velocity[1]).all())

    def test_unreliable_pressure(self):
        d = doc()
        for s in d['strokes']:
            for p in s['points'][:-1]:
                p['pressure'] = .5
        self.assertFalse(parse(encode(d)).measured.any())
        d['strokes'][0]['interrupted'] = True
        d['strokes'][0]['points'].pop()
        d['strokes'][1]['tool'] = 'mouse'
        page = parse(encode(d))
        self.assertFalse(page.ink.any())
        self.assertFalse(page.measured.any())
        with self.assertRaises(ValueError):
            page.training_example('纸', hold='')
